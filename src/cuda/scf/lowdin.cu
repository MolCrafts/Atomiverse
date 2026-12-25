#include "atomiverse/cuda/scf/internal/lowdin.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "cublas_dispatch.cuh"

namespace ATV::cuda {
std::vector<double>
lowdin_charge(const std::shared_ptr<const LowdinOutputs>& outputs,
              const cpu::Frame& frame) {
    if (!outputs
        || outputs->charge.size() != static_cast<size_t>(frame.nlocal()))
        throw std::invalid_argument(
            "lowdin_charge: missing or mismatched HF result");
    auto q = outputs->charge;
    if (units::has_frame_units(frame)) {
        const auto source = units::PhysicalUnits::from_style(
            units::frame_profile(frame), units::reduced_reference(frame));
        const auto native = units::PhysicalUnits::from_style("electronic");
        const units::Conversion charge(native.charge(), source.charge());
        for (auto& value : q)
            value = charge(value);
    }
    return q;
}

std::vector<double>
lowdin_spin(const std::shared_ptr<const LowdinOutputs>& outputs,
            const cpu::Frame& frame) {
    if (!outputs || outputs->spin.size() != static_cast<size_t>(frame.nlocal()))
        throw std::invalid_argument(
            "lowdin_spin: missing or mismatched HF result");
    return outputs->spin;
}

namespace scf::internal {
namespace {
constexpr int block = 128;

__global__ void diagonal(int n, const double* s, double* roots, int* status) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const double x = s[i * n + i];
    if (!(x > 0) || !isfinite(x)) {
        atomicOr(status, 1);
        roots[i] = 1;
    } else
        roots[i] = sqrt(x);
}

// Concatenate both spin blocks so the same pair of GEMMs handles UHF.
__global__ void normalize(int n, int na, int k, const double* s,
                          const double* a, const double* b, const double* roots,
                          double* metric, double* occupied, int* status) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = p % n, j = p / n;
    if (j < n) {
        const double v = i == j ? 1 : s[p] / (roots[i] * roots[j]);
        if (!isfinite(v))
            atomicOr(status, 1);
        metric[p] = isfinite(v) ? v : 0;
    }
    if (j < k)
        occupied[p] = roots[i] * (j < na ? a[p] : b[p - na * n]);
}

__global__ void eigen_roots(int n, double* eig, int* status) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if (status[1] || !(eig[i] > 0) || !isfinite(eig[i])) {
        atomicOr(status, 2);
        eig[i] = 0;
    } else
        eig[i] = sqrt(eig[i]);
}

__global__ void scale_rows(int n, int k, const double* eig, double* x) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n * k)
        x[p] *= eig[p % n];
}

using Sum = cub::BlockReduce<double, block>;
__global__ void norms(int n, int na, int k, bool restricted, const double* x,
                      double* ao) {
    __shared__ Sum::TempStorage tmp;
    const int i = blockIdx.x;
    double a = 0, b = 0;
    for (int j = threadIdx.x; j < k; j += block) {
        const double v = x[i + j * n];
        if (j < na)
            a += v * v;
        else
            b += v * v;
    }
    a = Sum(tmp).Sum(a);
    __syncthreads();
    b = Sum(tmp).Sum(b);
    if (!threadIdx.x) {
        if (restricted)
            b = a;
        ao[i] = a + b;
        ao[n + i] = a - b;
    }
}

__global__ void reduce_atoms(int n, const int* shell, const int* atom,
                             const int* z, const double* ao, double* atoms,
                             int* status) {
    __shared__ Sum::TempStorage tmp;
    const int a = blockIdx.x;
    double value = 0;
    for (int i = threadIdx.x; i < n; i += block)
        if (atom[shell[i]] == a)
            value += ao[i + blockIdx.y * n];
    value = Sum(tmp).Sum(value);
    if (!threadIdx.x) {
        if (!isfinite(value))
            atomicOr(status, 4);
        atoms[a + blockIdx.y * gridDim.x] = blockIdx.y ? value : z[a] - value;
    }
}
} // namespace

Lowdin::~Lowdin() {
    if (blas_)
        cublasDestroy(blas_);
    if (solver_)
        cusolverDnDestroy(solver_);
    if (host_)
        cudaFreeHost(host_);
    if (host_status_)
        cudaFreeHost(host_status_);
    if (metric_)
        cudaFree(metric_);
    if (work_)
        cudaFree(work_);
    if (status_)
        cudaFree(status_);
}

void Lowdin::build(cudaStream_t stream, const SCFWorkspace& ws,
                   const UhfBeta* beta) {
    const int n = ws.n, k = ws.n_occ + (beta ? beta->n_occ : 0);
    if (ws_ || n <= 0 || ws.natm <= 0 || !ws.S || !ws.C || !ws.d_ao_shell
        || !ws.d_shell_atom || !ws.d_atom_Z || (beta && !beta->C))
        throw std::invalid_argument(
            "lowdin: expected live Cartesian HF workspace");
    ws_ = &ws;
    beta_ = beta;
    stream_ = stream;
    if (cublasCreate(&blas_) != CUBLAS_STATUS_SUCCESS
        || cublasSetStream(blas_, stream) != CUBLAS_STATUS_SUCCESS
        || cusolverDnCreate(&solver_) != CUSOLVER_STATUS_SUCCESS
        || cusolverDnSetStream(solver_, stream) != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("lowdin: cannot bind linear algebra handles");
    const size_t nk = size_t(n) * k;
    ATV_CUDA_CHECK(device_malloc(
        &metric_,
        sizeof(double) * (size_t(n) * n + 4 * n + 2 * nk + 2 * ws.natm)));
    roots_ = metric_ + n * n;
    eig_ = roots_ + n;
    occupied_ = eig_ + n;
    projected_ = occupied_ + nk;
    ao_ = projected_ + nk;
    atoms_ = ao_ + 2 * n;
    if (detail::syevd_bufferSize(solver_, CUSOLVER_EIG_MODE_VECTOR,
                                 CUBLAS_FILL_MODE_LOWER, n, metric_, n, eig_,
                                 &lwork_)
        != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("lowdin: cannot size eigensolver");
    ATV_CUDA_CHECK(device_malloc(&work_, sizeof(double) * lwork_));
    ATV_CUDA_CHECK(device_malloc(&status_, 2 * sizeof(int)));
    ATV_CUDA_CHECK(cudaMallocHost(&host_, 2 * ws.natm * sizeof(double)));
    ATV_CUDA_CHECK(cudaMallocHost(&host_status_, sizeof(int)));
}

void Lowdin::enqueue() {
    const auto& ws = *ws_;
    const int n = ws.n, k = ws.n_occ + (beta_ ? beta_->n_occ : 0);
    const int rows = (n + block - 1) / block;
    const int tiles = (n * std::max(n, k) + block - 1) / block;
    ATV_CUDA_CHECK(cudaMemsetAsync(status_, 0, 2 * sizeof(int), stream_));
    diagonal<<<rows, block, 0, stream_>>>(n, ws.S, roots_, status_);
    normalize<<<tiles, block, 0, stream_>>>(n, ws.n_occ, k, ws.S, ws.C,
                                            beta_ ? beta_->C : nullptr, roots_,
                                            metric_, occupied_, status_);
    if (detail::syevd(solver_, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                      n, metric_, n, eig_, work_, lwork_, status_ + 1)
        != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("lowdin: overlap eigensolve failed");
    eigen_roots<<<rows, block, 0, stream_>>>(n, eig_, status_);
    if (k) {
        const double one = 1, zero = 0;
        if (detail::gemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, k, n, &one,
                         metric_, n, occupied_, n, &zero, projected_, n)
            != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("lowdin: occupied projection failed");
        scale_rows<<<(n * k + block - 1) / block, block, 0, stream_>>>(
            n, k, eig_, projected_);
        if (detail::gemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, n, k, n, &one,
                         metric_, n, projected_, n, &zero, occupied_, n)
            != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("lowdin: occupied transformation failed");
    }
    norms<<<n, block, 0, stream_>>>(n, ws.n_occ, k, !beta_, occupied_, ao_);
    reduce_atoms<<<dim3(ws.natm, 2), block, 0, stream_>>>(
        n, ws.d_ao_shell, ws.d_shell_atom, ws.d_atom_Z, ao_, atoms_, status_);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_, atoms_, 2 * ws.natm * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_status_, status_, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_));
}

std::shared_ptr<const LowdinOutputs> Lowdin::result() const {
    if (*host_status_ & 1)
        throw std::runtime_error("lowdin: invalid AO overlap");
    if (*host_status_ & 2)
        throw std::runtime_error(
            "lowdin: failed eigensolve or nonpositive overlap eigenvalue");
    if (*host_status_)
        throw std::runtime_error("lowdin: nonfinite population");
    auto out = std::make_shared<LowdinOutputs>();
    out->charge.assign(host_, host_ + ws_->natm);
    out->spin.assign(host_ + ws_->natm, host_ + 2 * ws_->natm);
    return out;
}
} // namespace scf::internal
} // namespace ATV::cuda
