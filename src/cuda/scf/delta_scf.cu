/// @file cuda/scf/delta_scf.cu
/// @brief Device MOM/IMOM selection (PySCF scf/addons.py:mom_occ_) and
/// first accepted canonical UHF state for each side of a vertical promotion.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cpu/scf/spin_analysis.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/delta_scf.cuh"
#include "atomiverse/cuda/scf/internal/diis_mixer.cuh"
#include "atomiverse/cuda/scf/internal/eigen_solver.cuh"
#include "cublas_dispatch.cuh"
#include <atomiverse/cuda/device/compat/cub/cub.cuh>

namespace ATV::cuda::scf::internal {
namespace {
constexpr int threads = 128;

void check_blas(cublasStatus_t code) {
    if (code != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("CUDA delta-SCF matrix operation failed");
}

__global__ void score(const double* projection, int k, double* scores,
                      int* indices) {
    using Reduce = cub::BlockReduce<double, threads>;
    __shared__ typename Reduce::TempStorage scratch;
    int j = blockIdx.x;
    double sum = 0;
    for (int i = threadIdx.x; i < k; i += threads) {
        double x = projection[j * k + i];
        sum += x * x;
    }
    double total = Reduce(scratch).Sum(sum);
    if (threadIdx.x == 0) {
        scores[j] = total;
        indices[j] = j;
    }
}

__global__ void gather(int n, const int* order, const double* C,
                       const double* prime, double* occupied,
                       double* selected_prime, double* mask) {
    int j = blockIdx.x, col = order[j];
    if (threadIdx.x == 0)
        mask[col] = 1;
    for (int i = threadIdx.x; i < n; i += threads) {
        occupied[j * n + i] = C[col * n + i];
        selected_prime[j * n + i] = prime[col * n + i];
    }
}

__global__ void seed(int n, int from, int to, const double* C,
                     double* reference) {
    int j = blockIdx.x, col = j == from ? to : j;
    for (int i = threadIdx.x; i < n; i += threads)
        reference[j * n + i] = C[col * n + i];
}

__global__ void polish(const DeltaStatus* state, int nn, const double* raw,
                       const double* transformed, double* work, double* H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (state->polishing && i < nn) {
        work[i] = raw[i];
        H[i] = transformed[i];
    }
}

__global__ void record_failure(DeltaStatus* state, const int* info) {
    if (!state->iterations && (info[0] || info[1]))
        state->failed = 1;
}

__global__ void accept(DeltaStatus* state, const int* flag,
                       const double* energy, int iteration) {
    if (state->iterations || state->failed)
        return;
    if (state->polishing && *flag) {
        state->iterations = iteration;
        state->energy = *energy;
    }
    state->polishing = *flag;
}

__global__ void snapshot(const DeltaStatus* state, int iteration, int n,
                         const double* C, const double* eig, const double* mask,
                         double* coefficients, double* energies,
                         double* occupations) {
    if (state->iterations != iteration)
        return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n)
        coefficients[i] = C[i];
    if (i < n) {
        energies[i] = eig[i];
        occupations[i] = mask[i];
    }
}
} // namespace

DeltaScf::Spin::Spin(int n, int count)
    : k(count), reference(n * k), weighted(n * k), occupied(n * k), mask(n),
      coefficients(n * n), energies(n), occupations(n) {}

DeltaScf::DeltaScf(int n, int na, int nb, cpu::scf::MomStyle style,
                   cudaStream_t stream)
    : n_(n), style_(style), stream_(stream), spins_{{n, na}, {n, nb}},
      status_(2, DeltaStatus{}), projection_(n * std::max(na, nb)), scores_(n),
      sorted_(n), prime_(projection_.size()), indices_(n), order_(n) {
    size_t bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(
        nullptr, bytes, scores_.data().get(), sorted_.data().get(),
        indices_.data().get(), order_.data().get(), n, 0, 64, stream_));
    scratch_.resize(bytes);
}

void DeltaScf::promote(cublasHandle_t handle, SCFWorkspace& ws, UhfBeta& beta,
                       int from, int to) {
    state_ = 1;
    const double one = 1, zero = 0;
    for (int s = 0; s < 2; ++s) {
        auto& spin = spins_[s];
        double* P = s ? beta.P : ws.P;
        if (!spin.k) {
            ATV_CUDA_CHECK(
                cudaMemsetAsync(P, 0, n_ * n_ * sizeof(double), stream_));
            continue;
        }
        auto* R = spin.reference.data().get();
        seed<<<spin.k, threads, 0, stream_>>>(
            n_, s ? -1 : from, to, spin.coefficients.data().get(), R);
        check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, n_, n_,
                                spin.k, &one, R, n_, R, n_, &zero, P, n_));
        check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n_, spin.k,
                                n_, &one, ws.S, n_, R, n_, &zero,
                                spin.weighted.data().get(), n_));
    }
}

const double* DeltaScf::select(int s, cublasHandle_t handle, const double* C,
                               double* prime, const double* S) {
    auto& spin = spins_[s];
    int k = spin.k;
    const double one = 1, zero = 0;
    auto* B = spin.weighted.data().get();
    auto* projection = projection_.data().get();
    check_blas(detail::gemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, k, n_, n_, &one,
                            B, n_, C, n_, &zero, projection, k));
    score<<<n_, threads, 0, stream_>>>(projection, k, scores_.data().get(),
                                       indices_.data().get());
    // Stable radix order retains increasing original identity on equal scores.
    size_t bytes = scratch_.size();
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(
        scratch_.data().get(), bytes, scores_.data().get(),
        sorted_.data().get(), indices_.data().get(), order_.data().get(), n_, 0,
        64, stream_));
    auto* mask = spin.mask.data().get();
    auto* occupied = spin.occupied.data().get();
    ATV_CUDA_CHECK(cudaMemsetAsync(mask, 0, n_ * sizeof(double), stream_));
    gather<<<k, threads, 0, stream_>>>(n_, order_.data().get(), C, prime,
                                       occupied, prime_.data().get(), mask);
    ATV_CUDA_CHECK(cudaMemcpyAsync(prime, prime_.data().get(),
                                   n_ * k * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream_));
    if (style_ == cpu::scf::MomStyle::MOM)
        check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n_, k, n_,
                                &one, S, n_, occupied, n_, &zero, B, n_));
    return occupied;
}

void DeltaScf::mix(DIISMixer& alpha, DIISMixer& beta, const SolverContext& ctx,
                   SCFWorkspace& ws, SCFWorkspace& other) {
    // P_old and C are dead until density formation and diagonalization.
    size_t bytes = n_ * n_ * sizeof(double);
    for (auto* spin : {&ws, &other}) {
        ATV_CUDA_CHECK(cudaMemcpyAsync(spin->P_old, spin->work, bytes,
                                       cudaMemcpyDeviceToDevice, stream_));
        ATV_CUDA_CHECK(cudaMemcpyAsync(spin->C, spin->H, bytes,
                                       cudaMemcpyDeviceToDevice, stream_));
    }
    alpha.step(ctx, ws, &beta, &other);
    for (auto* spin : {&ws, &other})
        polish<<<(n_ * n_ + threads - 1) / threads, threads, 0, stream_>>>(
            status_.data().get() + state_, n_ * n_, spin->P_old, spin->C,
            spin->work, spin->H);
}

void DeltaScf::diagonalize(EigenSolver& solver, const SolverContext& ctx,
                           SCFWorkspace& ws) {
    const int* info = solver.enqueue(ctx, ws);
    record_failure<<<1, 1, 0, stream_>>>(status_.data().get() + state_, info);
}

void DeltaScf::check(const SolverContext& ctx, SCFWorkspace& ws,
                     UhfBeta& beta) {
    auto* state = status_.data().get() + state_;
    accept<<<1, 1, 0, stream_>>>(state, ws.d_converged,
                                 &ctx.frame.scalars->energy, ctx.step + 1);
    for (int s = 0; s < 2; ++s) {
        auto& spin = spins_[s];
        snapshot<<<(n_ * n_ + threads - 1) / threads, threads, 0, stream_>>>(
            state, ctx.step + 1, n_, s ? beta.C : ws.C, s ? beta.eig : ws.eig,
            spin.mask.data().get(), spin.coefficients.data().get(),
            spin.energies.data().get(), spin.occupations.data().get());
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}

cpu::scf::DeltaScfResult
DeltaScf::retrieve(const SCFWorkspace& ws,
                   std::unique_ptr<cpu::scf::SlaterDeterminant>& determinant) {
    using namespace cpu::scf;
    DeltaStatus result[2];
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    ATV_CUDA_CHECK(cudaMemcpy(result, status_.data().get(), sizeof(result),
                              cudaMemcpyDeviceToHost));
    for (auto state : result) {
        if (state.failed)
            throw std::runtime_error("CUDA delta-SCF eigensolver failed");
        if (!state.iterations)
            throw std::runtime_error("CUDA delta-SCF did not converge");
    }
    const auto n = static_cast<size_t>(n_);
    RealMatrix S = RealMatrix::from_shape({n, n}), C[2], occupied[2];
    RealVector eps[2], mask[2];
    ATV_CUDA_CHECK(cudaMemcpy(S.data(), ws.S, S.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
    for (int s = 0; s < 2; ++s) {
        auto& spin = spins_[s];
        C[s].resize({n, n});
        occupied[s].resize({n, static_cast<size_t>(spin.k)});
        eps[s].resize({n});
        mask[s].resize({n});
        ATV_CUDA_CHECK(cudaMemcpy(C[s].data(), spin.coefficients.data().get(),
                                  n_ * n_ * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(eps[s].data(), spin.energies.data().get(),
                                  n_ * sizeof(double), cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(mask[s].data(), spin.occupations.data().get(),
                                  n_ * sizeof(double), cudaMemcpyDeviceToHost));
        int k = 0;
        for (int j = 0; j < n_; ++j)
            if (mask[s](j))
                std::copy_n(C[s].data() + j * n_, n_,
                            occupied[s].data() + k++ * n_);
    }
    determinant = std::make_unique<SlaterDeterminant>(
        std::move(C[0]), std::move(eps[0]), std::move(mask[0]), spins_[0].k,
        std::move(C[1]), std::move(eps[1]), std::move(mask[1]), spins_[1].k);
    determinant->set_spin_contamination(compute_spin_contamination(
        occupied[0], occupied[1], S, spins_[0].k, spins_[1].k));
    return {result[0].energy / units::kHartreeInEv,
            result[1].energy / units::kHartreeInEv,
            result[1].energy - result[0].energy, true, result[1].iterations};
}
} // namespace ATV::cuda::scf::internal
