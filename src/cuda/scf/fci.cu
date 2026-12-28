/// @file cuda/scf/fci.cu
/// @brief Full-space Slater–Condon matrix and device-resident RHF full CI.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/fci.cuh"
#include "atomiverse/cuda/scf/internal/fci_device.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include <cmath>
#include <cub/block/block_reduce.cuh>
#include <exception>
#include <stdexcept>

namespace ATV::cuda::scf::internal {
struct FciPacket {
    double one, energy, minus_energy, reference, residual, norm2, alpha, beta;
    int info[2];
};

namespace {
constexpr int threads = 256;

void check_solver(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("CUDA FCI: cuSOLVER failed: "
                                 + std::to_string(status));
}

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("CUDA FCI: cuBLAS failed: "
                                 + std::to_string(status));
}

// Join the two spin strings into one ordered list of spin orbitals.
// A substitution crosses exactly the occupied bits strictly between its ends.
__device__ int parity(unsigned state, int p, int q) {
    const unsigned between = ((1u << max(p, q)) - 1) & ~((2u << min(p, q)) - 1);
    return (__popc(state & between) & 1) ? -1 : 1;
}

struct Integrals {
    int m;
    const double *h, *g, *nuclear;

    __device__ double eri(int p, int r, int q, int t) const {
        return g[p % m + m * (r % m + m * (q % m + m * (t % m)))];
    }

    __device__ double element(unsigned a, unsigned b) const {
        unsigned holes = a & ~b, parts = b & ~a;
        int rank = __popc(holes);
        if (rank > 2)
            return 0;
        if (!rank) {
            double value = *nuclear;
            while (a) {
                int i = __ffs(a) - 1;
                a &= a - 1;
                value += h[(i % m) * (m + 1)];
                for (unsigned rest = a; rest; rest &= rest - 1) {
                    int j = __ffs(rest) - 1;
                    value += eri(i, i, j, j);
                    if (i / m == j / m)
                        value -= eri(i, j, j, i);
                }
            }
            return value;
        }
        int p = __ffs(holes) - 1, r = __ffs(parts) - 1;
        int sign = parity(a, p, r);
        if (rank == 2) {
            int q = __ffs(holes & (holes - 1)) - 1,
                t = __ffs(parts & (parts - 1)) - 1;
            sign *= parity(a ^ (1u << p) ^ (1u << r), q, t);
            return sign
                   * (eri(p, r, q, t)
                      - (p / m == q / m ? eri(p, t, q, r) : 0.0));
        }
        double value = h[p % m + m * (r % m)];
        for (unsigned rest = a & b; rest; rest &= rest - 1) {
            int j = __ffs(rest) - 1;
            value += eri(p, r, j, j);
            if (j / m == p / m)
                value -= eri(p, j, j, r);
        }
        return sign * value;
    }
};

__global__ void assemble(Integrals ints, const std::uint64_t* masks, int count,
                         double* H) {
    int j = blockIdx.y, i = j + blockIdx.x * blockDim.x + threadIdx.x;
    int d = count * count;
    if (i >= d)
        return;
    unsigned a = masks[i / count] | (masks[i % count] << ints.m);
    unsigned b = masks[j / count] | (masks[j % count] << ints.m);
    double v = ints.element(a, b);
    H[i + d * j] = v;
    if (i != j)
        H[j + d * i] = v;
}

struct Population {
    double norm2, alpha, beta;
    __device__ Population operator+(Population b) const {
        return {norm2 + b.norm2, alpha + b.alpha, beta + b.beta};
    }
};

// Both solvers return ascending eigenpairs. Check the first column against
// the untouched Hamiltonian, including the spin populations of its strings.
__global__ void diagnostics(const double* vector, const double* values,
                            const std::uint64_t* masks, int count,
                            const SystemScalars* scalars, double* residual,
                            FciPacket* packet) {
    using Reduce = cub::BlockReduce<Population, threads>;
    __shared__ typename Reduce::TempStorage scratch;
    Population local{};
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * count) {
        double c = vector[i], w = c * c;
        residual[i] = c;
        local = {w, w * __popcll(masks[i / count]),
                 w * __popcll(masks[i % count])};
    }
    auto sum = Reduce(scratch).Sum(local);
    if (!threadIdx.x) {
        atomicAdd(&packet->norm2, sum.norm2);
        atomicAdd(&packet->alpha, sum.alpha);
        atomicAdd(&packet->beta, sum.beta);
    }
    if (!i) {
        packet->one = 1;
        packet->energy = values[0];
        packet->reference = scalars->energy / units::kHartreeInEv;
        packet->minus_energy = -packet->energy;
    }
}
} // namespace

FCIDevice::~FCIDevice() {
    solver_.destroy();
    if (blas_)
        cublasDestroy(blas_);
    cudaFree(ci_.H);
    cudaFree(ci_.C);
    cudaFree(ci_.eig);
    cudaFree(first_);
    cudaFree(second_);
    cudaFree(h_);
    cudaFree(masks_);
    cudaFree(work_);
    if (dense_)
        cusolverDnDestroy(dense_);
    cudaFree(residual_);
    cudaFree(packet_);
    if (host_)
        cudaFreeHost(host_);
}

void FCIDevice::prepare_device_(const SCFWorkspace& ws, cuda::Context&,
                                cuda::Frame& frame, bool) {
    orbitals_ = ws.n;
    occupied_ = ws.n_occ;
    const int d = cpu::scf::ci_dimension(ws.n, occupied_, occupied_);
    if (!ws.C || !ws.Hcore || !ws.ERI || !ws.d_V_nuc || !frame.scalars)
        throw std::invalid_argument(
            "CUDA FCI: missing RHF integrals or orbitals");
    auto masks = cpu::scf::enumerate_strings(ws.n, occupied_);
    strings_ = masks.size();
    auto stream = static_cast<cudaStream_t>(ctx_.stream);
    ATV_CUDA_CHECK(device_malloc(&masks_, strings_ * sizeof(*masks_)));
    ATV_CUDA_CHECK(cudaMemcpyAsync(masks_, masks.data(),
                                   strings_ * sizeof(*masks_),
                                   cudaMemcpyHostToDevice, stream));
    const int n2 = ws.n * ws.n;
    ci_.n = d;
    ATV_CUDA_CHECK(device_malloc(&first_, n2 * n2 * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&second_, n2 * n2 * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&h_, n2 * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&ci_.H, d * d * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&ci_.C, d * d * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&ci_.eig, d * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&residual_, d * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&packet_, sizeof(FciPacket)));
    ATV_CUDA_CHECK(cudaMallocHost(&host_, sizeof(FciPacket)));
    check_blas(cublasCreate(&blas_));
    check_blas(cublasSetStream(blas_, stream));
    if (d <= EigenSolver::jacobi_limit) {
        solver_.build(ctx_, ci_);
    } else {
        check_solver(cusolverDnCreate(&dense_));
        check_solver(cusolverDnSetStream(dense_, stream));
        int found = 0;
        check_solver(cusolverDnDsyevdx_bufferSize(
            dense_, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I,
            CUBLAS_FILL_MODE_LOWER, d, ci_.C, d, 0., 0., 1, 1, &found, ci_.eig,
            &work_size_));
        ATV_CUDA_CHECK(device_malloc(&work_, work_size_ * sizeof(double)));
    }
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void FCIDevice::evaluate_device_(const SCFWorkspace& ws, cuda::Context&,
                                 cuda::Frame& frame, bool) {
    auto stream = static_cast<cudaStream_t>(ctx_.stream);
    int m = orbitals_, m3 = m * m * m, d = ci_.n;
    ATV_CUDA_CHECK(cudaMemsetAsync(packet_, 0, sizeof(FciPacket), stream));
    double one = 1, zero = 0;
    check_blas(cublasDgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one,
                           ws.Hcore, m, ws.C, m, &zero, first_, m));
    check_blas(cublasDgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, m, m, m, &one, ws.C,
                           m, first_, m, &zero, h_, m));
    const double* input = ws.ERI;
    for (int axis = 0; axis < 4; ++axis) {
        double* output = axis % 2 ? second_ : first_;
        check_blas(cublasDgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, m3, m, m, &one,
                               input, m, ws.C, m, &zero, output, m3));
        input = output;
    }
    int blocks = (d + threads - 1) / threads;
    assemble<<<dim3(blocks, d), threads, 0, stream>>>(
        {m, h_, input, ws.d_V_nuc}, masks_, strings_, ci_.H);
    ATV_CUDA_CHECK(cudaGetLastError());
}

double FCIDevice::retrieve_result_(cuda::Context&) {
    auto stream = static_cast<cudaStream_t>(ctx_.stream);
    const int d = ci_.n;
    // syevdx returns a host eigenpair count. Keep it strictly in the final
    // retrieval after RHF, never in the iteration or device evaluation.
    if (dense_) {
        ATV_CUDA_CHECK(cudaMemcpyAsync(ci_.C, ci_.H, d * d * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream));
        int found = 0;
        check_solver(cusolverDnDsyevdx(
            dense_, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I,
            CUBLAS_FILL_MODE_LOWER, d, ci_.C, d, 0., 0., 1, 1, &found, ci_.eig,
            work_, work_size_, packet_->info));
        if (found != 1)
            throw std::runtime_error("CUDA FCI: missing ground state");
    } else {
        solver_.launch(ctx_, ci_, packet_->info);
    }
    diagnostics<<<(d + threads - 1) / threads, threads, 0, stream>>>(
        ci_.C, ci_.eig, masks_, strings_, ctx_.frame.scalars, residual_,
        packet_);
    ATV_CUDA_CHECK(cudaGetLastError());
    check_blas(cublasSetPointerMode(blas_, CUBLAS_POINTER_MODE_DEVICE));
    check_blas(cublasDsymv(blas_, CUBLAS_FILL_MODE_LOWER, d, &packet_->one,
                           ci_.H, d, ci_.C, 1, &packet_->minus_energy,
                           residual_, 1));
    check_blas(cublasDnrm2(blas_, d, residual_, 1, &packet_->residual));
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_, packet_, sizeof(FciPacket),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto& p = *host_;
    if (p.info[0] || p.info[1] || !std::isfinite(p.energy))
        throw std::runtime_error(
            "CUDA FCI: eigensolver failed or exhausted sweeps");
    if (!(std::abs(p.norm2 - 1) <= 1e-10))
        throw std::runtime_error("CUDA FCI: ground state is not normalized");
    const cpu::scf::CiDiagnostics state{p.residual / std::sqrt(p.norm2),
                                        p.alpha / p.norm2, p.beta / p.norm2};
    result = state.checked_fci_result("CUDA FCI", orbitals_, ci_.n, occupied_,
                                      p.energy, p.reference);
    return p.reference;
}
} // namespace ATV::cuda::scf::internal

namespace ATV::cuda::scf {
cpu::scf::FCIResult FCI<RHF>::calc_energy(cpu::Frame& frame) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) {
            return calc_energy(native);
        });
    mf_.energy_available_ = false;
    mf_.cache_host_types(frame);
    try {
        mf_.setup_pass(frame);
        auto& ctx = mf_.backend_->context();
        auto& device_frame = mf_.backend_->frame();
        ctx.exec.forces_requested = false;
        ctx.exec.stress_requested = false;
        cpu::scf::FCIResult result;
        {
            internal::FCIDevice device({ctx.stream, device_frame, 0});
            mf_.drive_loop_(ctx, device_frame, mf_.max_iter, false, true,
                            &device);
            result = device.result;
        }
        // Match CPU FCI: the Frame retains the RHF reference energy.
        // The final packet already contains it. Avoid downloading coordinates.
        mf_.release_backend_();
        frame.meta.get(kEnergy) = mf_.energy() * units::kHartreeInEv;
        frame.meta.get(kEnergyElectronic) = frame.meta.get(kEnergy);
        return result;
    } catch (...) {
        auto failure = std::current_exception();
        mf_.energy_available_ = false;
        try {
            mf_.release_backend_();
        } catch (...) { // Preserve the original failure.
        }
        std::rethrow_exception(failure);
    }
}
} // namespace ATV::cuda::scf
