#ifdef ATV_ESP_REPLAY
#include "esp_samples.h"
#endif
#include "../scf/internal/esp_fit.cuh"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/observe/internal/esp_units.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/observe/esp_charges.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "esp_grid.cuh"
#include <algorithm>
#include <cmath>
#include <limits>

namespace ATV::cuda::scf::internal {
namespace {
void checked(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("ESP cuBLAS failure "
                                 + std::to_string(status));
}
void checked(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("ESP cuSOLVER failure "
                                 + std::to_string(status));
}

// Sites and probes are in Bohr. The leading dimension of D is points.
__global__ void design_matrix(const double* grid, const double* sites,
                              int points, int atoms, double* design) {
    const size_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= points)
        return;
    for (int a = blockIdx.y; a < atoms; a += gridDim.y) {
        double r2 = 0;
        for (int d = 0; d < 3; ++d) {
            const double v = grid[3 * k + d] - sites[3ull * a + d];
            r2 += v * v;
        }
        design[k + size_t(a) * points] = 1.0 / sqrt(r2);
    }
}

__global__ void nuclear_charges(const int* Z, int atoms, double* charges) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < atoms)
        charges[i] = Z[i];
}

__global__ void constrain(double* matrix, double* rhs, int atoms,
                          double total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= atoms)
        matrix[atoms + size_t(i) * (atoms + 1)] = i == atoms ? 0 : 1;
    if (i == atoms)
        rhs[i] = total;
}

__global__ void invert_modes(double* projected, const double* eigen, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    // SYEVD sorts algebraically. The larger absolute endpoint is the
    // spectral norm, including the negative Lagrange multiplier mode.
    const double cutoff = 1e-12 * fmax(fabs(eigen[0]), fabs(eigen[n - 1]));
    projected[i] = fabs(eigen[i]) > cutoff ? projected[i] / eigen[i] : 0;
}

// Complete b - Kx from Dᵀ(V - Dq), the multiplier and the charge defect.
__global__ void correction_rhs(double* correction, const double* solution,
                               int atoms, double total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < atoms)
        correction[i] -= solution[atoms];
    if (i == atoms)
        correction[i] = total - correction[i];
}

// An invalid eigenmode or charge sets a sticky flag beside solver info.
__global__ void finish(double* rhs, int n, const int* info,
                       const double* energy, const double* eigen) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && (!isfinite(rhs[i]) || !isfinite(eigen[i])))
        atomicAdd(rhs + n + 2, 1.);
    if (i == 0) {
        rhs[n] = energy ? *energy : 0;
        rhs[n + 1] = *info;
    }
}
} // namespace

EspFit::EspFit(const cpu::Frame& frame, Points grid,
               std::optional<units::Unit> grid_unit)
    : frame_(frame), grid_(std::move(grid)),
      source_(cpu::internal::esp_data_units(frame)),
      charge_(source_.charge(),
              units::PhysicalUnits::from_style("electronic").charge()),
      atoms_(frame.nlocal()), points_(0) {
    constexpr int limit = std::numeric_limits<int>::max() - kDefaultBlock;
    if (atoms_ <= 0 || atoms_ >= limit || grid_.empty() || grid_.size() > limit)
        throw std::invalid_argument("ESP requires nonempty sites and probes "
                                    "within dense solver limits");
    points_ = static_cast<int>(grid_.size());
    const units::Conversion length(
        grid_unit.value_or(source_.length()),
        units::PhysicalUnits::from_style("electronic").length());
    for (auto& p : grid_)
        for (auto& x : p)
            x = length(x) * units::kAngstromInBohr;
    charges_.resize(atoms_);
}

EspFit::EspFit(const cpu::Frame& frame, EspGrid& grid)
    : frame_(frame), source_(cpu::internal::esp_data_units(frame)),
      charge_(source_.charge(),
              units::PhysicalUnits::from_style("electronic").charge()),
      atoms_(frame.nlocal()), points_(grid.size), charges_(atoms_),
      grid_d_(grid.coords.data().get()) {
    if (!points_)
        throw std::invalid_argument("ESP requires nonempty sites and probes");
}
EspFit::~EspFit() {
    if (!grid_.empty() && grid_d_)
        cudaFree(grid_d_);
    if (pairs_)
        cudaFree(pairs_);
    if (descriptors_)
        cudaFree(descriptors_);
    if (partial_)
        cudaFree(partial_);
    if (offsets_)
        cudaFree(offsets_);
    if (reduction_)
        cudaFree(reduction_);
    if (charge_scratch_)
        cudaFree(charge_scratch_);

    if (solver_)
        cusolverDnDestroy(solver_);
    if (blas_)
        cublasDestroy(blas_);
    for (auto* p : {sites_, design_, potential_, matrix_, rhs_, eigen_,
                    projection_, work_, cart_, temp_})
        if (p)
            cudaFree(p);
    if (info_)
        cudaFree(info_);
    if (host_)
        cudaFreeHost(host_);
}

void EspFit::prepare(cudaStream_t stream, const SCFWorkspace* ws) {
    stream_ = stream;
    checked(cublasCreate(&blas_));
    checked(cublasSetStream(blas_, stream));
    checked(cusolverDnCreate(&solver_));
    checked(cusolverDnSetStream(solver_, stream));
    const int n = atoms_ + 1;
    auto alloc = [](double*& ptr, size_t count) {
        ATV_CUDA_CHECK(device_malloc(&ptr, count * sizeof(double)));
    };
    if (!grid_.empty())
        alloc(grid_d_, 3ull * points_);
    alloc(design_, size_t(points_) * atoms_);
    alloc(potential_, points_);
    alloc(matrix_, size_t(n) * n);
    alloc(rhs_, n + 3);
    alloc(eigen_, n);
    alloc(projection_, n);
    ATV_CUDA_CHECK(device_malloc(&info_, sizeof(int)));
    size_t host_count = n + 3;
#ifdef ATV_ESP_REPLAY
    host_count += points_;
#endif
    ATV_CUDA_CHECK(cudaMallocHost(&host_, host_count * sizeof(double)));
    checked(cusolverDnDsyevd_bufferSize(solver_, CUSOLVER_EIG_MODE_VECTOR,
                                        CUBLAS_FILL_MODE_LOWER, n, matrix_, n,
                                        eigen_, &lwork_));
    alloc(work_, std::max(lwork_, n));
    if (ws && ws->d_c2s) {
        alloc(temp_, size_t(ws->n_cart) * ws->n);
        alloc(cart_, size_t(ws->n_cart) * ws->n_cart);
    }
    if (grid_.empty()) {
        to_bohr<<<grid_size(points_), kDefaultBlock, 0, stream>>>(grid_d_,
                                                                  points_);
        ATV_CUDA_CHECK(cudaGetLastError());
    } else {
        ATV_CUDA_CHECK(cudaMemcpyAsync(grid_d_, grid_.data(),
                                       3ull * points_ * sizeof(double),
                                       cudaMemcpyHostToDevice, stream));
    }
    if (ws)
        prepare_pairs(*ws);
    else
        alloc(sites_, 3ull * atoms_);
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, charge_bytes_, rhs_,
                                          work_ + atoms_, atoms_, stream));
    ATV_CUDA_CHECK(device_malloc(&charge_scratch_, charge_bytes_));
    ATV_CUDA_CHECK(cudaMemsetAsync(rhs_ + n + 2, 0, sizeof(double), stream));
}

std::vector<double> EspFit::molecular(RHF& method) {
    total_ = method.charge;
    method.run_readonly_(frame_, nullptr, this);
    return std::move(charges_);
}

std::vector<double>
EspFit::supplied(std::vector<double> values, double total,
                 std::optional<units::Unit> potential_unit) {
    if (values.size() != grid_.size())
        throw std::invalid_argument("ESP potential and grid sizes differ");
    const auto e = units::PhysicalUnits::from_style("electronic");
    cpu::internal::esp_to_atomic_potential(values, frame_, source_,
                                           potential_unit);
    total_ = charge_(total);
    const units::Conversion length(source_.length(), e.length());
    Points positions(atoms_);
    const auto x = frame_.span(kAtom_x), y = frame_.span(kAtom_y),
               z = frame_.span(kAtom_z);
    for (int i = 0; i < atoms_; ++i)
        positions[i] = {length(x[i]) * units::kAngstromInBohr,
                        length(y[i]) * units::kAngstromInBohr,
                        length(z[i]) * units::kAngstromInBohr};
    prepare(nullptr, nullptr);
    ATV_CUDA_CHECK(cudaMemcpyAsync(sites_, positions.data(),
                                   3ull * atoms_ * sizeof(double),
                                   cudaMemcpyHostToDevice, stream_));
    ATV_CUDA_CHECK(cudaMemcpyAsync(potential_, values.data(),
                                   points_ * sizeof(double),
                                   cudaMemcpyHostToDevice, stream_));
    solve(nullptr, nullptr);
    return std::move(charges_);
}

double EspFit::solve(const SCFWorkspace* ws, const double* energy) {
    const double one = 1, zero = 0;
    const int n = atoms_ + 1;
    const int blocks = grid_size(points_);
    design_matrix<<<dim3(blocks, std::min(atoms_, 65535)), kDefaultBlock, 0,
                    stream_>>>(grid_d_, ws ? ws->d_atom_pos : sites_, points_,
                               atoms_, design_);
    ATV_CUDA_CHECK(cudaGetLastError());
    if (ws) {
        const int c = ws->n_cart, s = ws->n;
        if (ws->d_c2s) {
            checked(cublasDgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, c, s, s, &one,
                                ws->d_c2s, c, ws->P, s, &zero, temp_, c));
            checked(cublasDgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_T, c, c, s, &one,
                                temp_, c, ws->d_c2s, c, &zero, cart_, c));
        }
        electronic_potential(*ws, cart_ ? cart_ : ws->P);
        nuclear_charges<<<grid_size(atoms_), kDefaultBlock, 0, stream_>>>(
            ws->d_atom_Z, atoms_, projection_);
        const double negative = -1;
        checked(cublasDgemv(blas_, CUBLAS_OP_N, points_, atoms_, &one, design_,
                            points_, projection_, 1, &negative, potential_, 1));
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    checked(cublasDsyrk(blas_, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, atoms_,
                        points_, &one, design_, points_, &zero, matrix_, n));
    checked(cublasDgemv(blas_, CUBLAS_OP_T, points_, atoms_, &one, design_,
                        points_, potential_, 1, &zero, rhs_, 1));
    constrain<<<grid_size(n), kDefaultBlock, 0, stream_>>>(matrix_, rhs_,
                                                           atoms_, total_);
    ATV_CUDA_CHECK(cudaGetLastError());
    checked(cusolverDnDsyevd(solver_, CUSOLVER_EIG_MODE_VECTOR,
                             CUBLAS_FILL_MODE_LOWER, n, matrix_, n, eigen_,
                             work_, lwork_, info_));
    auto apply_inverse = [&](const double* input, const double* beta) {
        checked(cublasDgemv(blas_, CUBLAS_OP_T, n, n, &one, matrix_, n, input,
                            1, &zero, projection_, 1));
        invert_modes<<<grid_size(n), kDefaultBlock, 0, stream_>>>(projection_,
                                                                  eigen_, n);
        ATV_CUDA_CHECK(cudaGetLastError());
        checked(cublasDgemv(blas_, CUBLAS_OP_N, n, n, &one, matrix_, n,
                            projection_, 1, beta, rhs_, 1));
    };
    apply_inverse(rhs_, &zero);

    // One refinement using the original design instead of the rounded Gram
    // matrix. Probe coordinates and SYEVD scratch are dead at this point.
    const double minus_one = -1;
    checked(cublasDcopy(blas_, points_, potential_, 1, grid_d_, 1));
    checked(cublasDgemv(blas_, CUBLAS_OP_N, points_, atoms_, &minus_one,
                        design_, points_, rhs_, 1, &one, grid_d_, 1));
    checked(cublasDgemv(blas_, CUBLAS_OP_T, points_, atoms_, &one, design_,
                        points_, grid_d_, 1, &zero, work_, 1));
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(charge_scratch_, charge_bytes_, rhs_,
                                          work_ + atoms_, atoms_, stream_));
    correction_rhs<<<grid_size(n), kDefaultBlock, 0, stream_>>>(work_, rhs_,
                                                                atoms_, total_);
    ATV_CUDA_CHECK(cudaGetLastError());
    apply_inverse(work_, &one);
    finish<<<grid_size(n), kDefaultBlock, 0, stream_>>>(rhs_, n, info_, energy,
                                                        eigen_);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_, rhs_, (n + 3) * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_));
#ifdef ATV_ESP_REPLAY
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_ + n + 3, potential_,
                                   points_ * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_));
#endif
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
#ifdef ATV_ESP_REPLAY
    ATV::internal::esp_samples.assign(host_ + n + 3, host_ + n + 3 + points_);
#endif
    if (host_[n + 1] != 0 || host_[n + 2] != 0 || !std::isfinite(host_[n]))
        throw std::runtime_error("ESP eigensolve failed or nonfinite solution");
    for (int i = 0; i < atoms_; ++i)
        charges_[i] = charge_.inverse(host_[i]);
    return host_[n] / units::kHartreeInEv;
}
} // namespace ATV::cuda::scf::internal

namespace ATV::cuda {

scf::internal::Points MKCharges::grid(const cpu::Frame& frame) const {
    return scf::internal::EspGrid(frame, *this).retrieve(frame);
}
std::vector<double> MKCharges::fit(scf::RHF& method,
                                   const cpu::Frame& frame) const {
    // The probes surround the same whole molecule that the HF run solves.
    cpu::Frame whole(frame);
    const cpu::internal::OpenPositions open(
        whole, cpu::internal::OpenPositions::From::first_atom);
    scf::internal::EspGrid probes(whole, *this);
    return scf::internal::EspFit(whole, probes).molecular(method);
}
std::vector<double>
MKCharges::fit_potential(const std::vector<double>& V,
                         const scf::internal::Points& points,
                         const cpu::Frame& frame, double total,
                         std::optional<units::Unit> potential_unit,
                         std::optional<units::Unit> grid_unit) const {
    return scf::internal::EspFit(frame, points, grid_unit)
        .supplied(V, total, potential_unit);
}

scf::internal::Points ChelpgCharges::grid(const cpu::Frame& frame) const {
    return scf::internal::EspGrid(frame, *this).retrieve(frame);
}
std::vector<double> ChelpgCharges::fit(scf::RHF& method,
                                       const cpu::Frame& frame) const {
    // The probes surround the same whole molecule that the HF run solves.
    cpu::Frame whole(frame);
    const cpu::internal::OpenPositions open(
        whole, cpu::internal::OpenPositions::From::first_atom);
    scf::internal::EspGrid probes(whole, *this);
    return scf::internal::EspFit(whole, probes).molecular(method);
}
std::vector<double>
ChelpgCharges::fit_potential(const std::vector<double>& V,
                             const scf::internal::Points& points,
                             const cpu::Frame& frame, double total,
                             std::optional<units::Unit> potential_unit,
                             std::optional<units::Unit> grid_unit) const {
    return scf::internal::EspFit(frame, points, grid_unit)
        .supplied(V, total, potential_unit);
}
} // namespace ATV::cuda
