/// @file cuda/scf/diis_mixer.cu
/// @brief Device CDIIS (Pulay) Fock mixer + Saunders–Hillier level shift.
///
/// The commutator, history Gram matrix, Pulay LU solve, extrapolation and
/// level shift stay on device. cuBLAS owns dense contractions; cuSOLVER owns
/// pivoted LU. Build reserves all scratch; step transfers no scientific data.

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/scf/internal/diis_mixer.cuh"

#include "atomiverse/cuda/linalg/pulay.cuh"

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "cublas_dispatch.cuh"

#include "atomiverse/cuda/frame/types.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ATV {
namespace cuda {
namespace scf {
namespace internal {
namespace {

/// @brief F' += λ on the diagonal (col-major n×n). Same kernel as rhf_fock.cu.
__global__ void add_diagonal_kernel(prec_t* __restrict__ M, prec_t lambda,
                                    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        M[i + i * n] += lambda;
}

// The constrained Pulay minimizer is unchanged by a positive scalar.
// Keep small but independent residuals above the absolute LU pivot floor.
// A zero Gram matrix still takes the solver's singular-history path.
__global__ void normalize_gram(double* gram, int m) {
    __shared__ double scale;
    if (threadIdx.x == 0) {
        double trace = 0;
        for (int i = 0; i < m; i++)
            trace += gram[i * (m + 1)];
        scale = trace > 0 ? trace : 1;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < m * m; i += blockDim.x)
        gram[i] /= scale;
}

// Scale the joint error norm before the bordered LU. A relative diagonal
// penalty bounds coefficients for nearly dependent histories. The absolute
// LU pivot guard would otherwise discard all history near a stationary point.
__global__ void condition_joint_gram(double* gram, int m) {
    __shared__ double scale;
    if (threadIdx.x == 0) {
        scale = 0;
        for (int i = 0; i < m; ++i)
            scale = fmax(scale, gram[i * m + i]);
    }
    __syncthreads();
    if (scale > 0)
        for (int i = threadIdx.x; i < m * m; i += blockDim.x)
            gram[i] = gram[i] / scale + (i % (m + 1) == 0 ? 1e-12 : 0.0);
}

/// A polishing iteration diagonalizes the bare Fock matrix.
__global__ void copy_if_polishing(const int* polishing, const prec_t* from,
                                  prec_t* to, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (*polishing && i < count)
        to[i] = from[i];
}

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("CUDA DIIS cuBLAS status "
                                 + std::to_string(static_cast<int>(status)));
}

void check_solver(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("CUDA DIIS cuSOLVER status "
                                 + std::to_string(static_cast<int>(status)));
}

} // namespace

DIISMixer::DIISMixer(int max_vectors, int start_iter, double level_shift)
    : max_vectors_(max_vectors), start_iter_(start_iter),
      level_shift_(level_shift) {
    if (max_vectors < 1)
        throw std::invalid_argument("CUDA DIIS: max_vectors must be positive");
}

void DIISMixer::build(const SolverContext& ctx, SCFWorkspace& ws) {
    if (built_)
        throw std::logic_error("CUDA DIIS: build called twice without destroy");
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    n_ = ws.n;
    if (n_ <= 0) {
        built_ = true;
        return;
    }
    if (n_ > std::numeric_limits<int>::max() / n_
        || max_vectors_ == std::numeric_limits<int>::max()
        || max_vectors_ + 1
               > std::numeric_limits<int>::max() / (max_vectors_ + 1))
        throw std::invalid_argument(
            "CUDA DIIS: matrix dimensions exceed BLAS int range");
    const int nn = n_ * n_;
    const int dim = max_vectors_ + 1;
    const size_t mat_bytes = static_cast<size_t>(nn)
                             * static_cast<size_t>(max_vectors_)
                             * sizeof(prec_t);
    try {
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_F_hist_, mat_bytes));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_e_hist_, mat_bytes));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_err_, static_cast<size_t>(nn)
                                                             * sizeof(prec_t)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(
            &d_temp1_, static_cast<size_t>(nn) * sizeof(prec_t)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(
            &d_temp2_, static_cast<size_t>(nn) * sizeof(prec_t)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(
            &d_B_,
            static_cast<size_t>(max_vectors_) * max_vectors_ * sizeof(prec_t)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(
            &d_pulay_, static_cast<size_t>(dim) * dim * sizeof(prec_t)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_c_, static_cast<size_t>(dim)
                                                           * sizeof(prec_t)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(
            &d_pivots_, static_cast<size_t>(dim) * sizeof(int)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_info_, 2 * sizeof(int)));
        ATV_CUDA_CHECK(cudaMemsetAsync(d_F_hist_, 0, mat_bytes, stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(d_e_hist_, 0, mat_bytes, stream));

        cublasHandle_t handle = nullptr;
        check_blas(cublasCreate(&handle));
        cublas_handle_ = handle;
        check_blas(cublasSetStream(handle, stream));
        cusolverDnHandle_t solver = nullptr;
        check_solver(cusolverDnCreate(&solver));
        cusolver_handle_ = solver;
        check_solver(cusolverDnSetStream(solver, stream));
        int lwork = 0;
        // Query each actual dimension: library workspace size need not be
        // monotone in matrix order. This runs only during setup.
        for (int order = 3; order <= dim; ++order) {
            int required = 0;
            check_solver(cusolverDnDgetrf_bufferSize(
                solver, order, order, d_pulay_, order, &required));
            if (required > lwork)
                lwork = required;
        }
        if (lwork > 0)
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(
                &d_solver_work_, static_cast<size_t>(lwork) * sizeof(prec_t)));
        hist_count_ = 0;
        hist_start_ = 0;
        built_ = true;
    } catch (...) {
        destroy();
        throw;
    }
}

void DIISMixer::reset() {
    hist_count_ = 0;
    hist_start_ = 0;
}

void DIISMixer::measure_error_(const SolverContext& ctx, SCFWorkspace& ws) {
    auto& scf = ws;
    if (scf.n <= 0 || !built_)
        return;
    if (scf.n != n_)
        throw std::invalid_argument(
            "CUDA DIIS: matrix order changed after build");
    if (!scf.S || !scf.X || !scf.work || !scf.P || !scf.H || !scf.F_prime)
        throw std::invalid_argument(
            "CUDA DIIS: missing overlap, density or Fock workspace");

    auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto handle = static_cast<cublasHandle_t>(cublas_handle_);
    check_blas(cublasSetStream(handle, stream));
    check_blas(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));

    const int n = scf.n;
    const int nn = n * n;
    const work_t one = work_t(1);
    const work_t zero = work_t(0);
    const work_t neg_one = work_t(-1);

    if (scf.orthonormal_diis()) {
        // In the orthonormal basis P' = 2 C'occ C'occ^T. Forming the
        // commutator here avoids transforming a noisy AO cancellation.
        const work_t two = 2;
        check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, n, n,
                                scf.n_occ, &two, scf.C_prime, n, scf.C_prime, n,
                                &zero, d_temp1_, n));
        check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
                                scf.F_prime, n, d_temp1_, n, &zero, d_err_, n));
        check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                                &neg_one, d_temp1_, n, scf.F_prime, n, &one,
                                d_err_, n));
        return;
    }

    // ── e = Xᵀ (F P S − S P F) X  (unshifted F in scf.work) ───────────
    // t1 = P S
    check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
                            scf.P, n, scf.S, n, &zero, d_temp1_, n));
    // t2 = F (P S) = F P S
    check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
                            scf.work, n, d_temp1_, n, &zero, d_temp2_, n));
    // t1 = P F
    check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
                            scf.P, n, scf.work, n, &zero, d_temp1_, n));
    // err = S (P F) = S P F   then  FPS − SPF → d_err_
    check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
                            scf.S, n, d_temp1_, n, &zero, d_err_, n));
    check_blas(detail::axpy(handle, nn, &neg_one, d_err_, 1, d_temp2_,
                            1)); // t2 = FPS−SPF
    // t1 = (FPS−SPF) X
    check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
                            d_temp2_, n, scf.X, n, &zero, d_temp1_, n));
    // e = Xᵀ t1
    check_blas(detail::gemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one,
                            scf.X, n, d_temp1_, n, &zero, d_err_, n));
}

void DIISMixer::transform_fock_(const SolverContext& ctx, SCFWorkspace& ws) {
    auto& scf = ws;
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto handle = static_cast<cublasHandle_t>(cublas_handle_);
    const int n = scf.n;
    const int nn = n * n;
    const work_t one = work_t(1);
    const work_t zero = work_t(0);
    if (!scf.orthonormal_diis()) {
        // ── F′ = Xᵀ F X → H / F_prime (EigenSolver input) ────────────────
        check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
                                scf.work, n, scf.X, n, &zero, d_temp1_, n));
        check_blas(detail::gemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one,
                                scf.X, n, d_temp1_, n, &zero, scf.F_prime, n));
    }
    ATV_CUDA_CHECK(cudaMemcpyAsync(scf.H, scf.F_prime,
                                   static_cast<size_t>(nn) * sizeof(prec_t),
                                   cudaMemcpyDeviceToDevice, stream));
}

void DIISMixer::canonicalize(const SolverContext& ctx, SCFWorkspace& ws) {
    if (ws.n <= 0 || !built_)
        return;
    measure_error_(ctx, ws);
    transform_fock_(ctx, ws);
}

void DIISMixer::push_(const SolverContext& ctx, SCFWorkspace& scf, int slot) {
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    const int nn = scf.n * scf.n;
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(d_F_hist_ + static_cast<size_t>(slot) * nn,
                        scf.orthonormal_diis() ? scf.F_prime : scf.work,
                        static_cast<size_t>(nn) * sizeof(prec_t),
                        cudaMemcpyDeviceToDevice, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(d_e_hist_ + static_cast<size_t>(slot) * nn,
                                   d_err_,
                                   static_cast<size_t>(nn) * sizeof(prec_t),
                                   cudaMemcpyDeviceToDevice, stream));
}

void DIISMixer::step(const SolverContext& ctx, SCFWorkspace& ws,
                     DIISMixer* partner, SCFWorkspace* other,
                     const int* polishing) {
    if ((partner == nullptr) != (other == nullptr)
        || (partner
            && (partner->max_vectors_ != max_vectors_ || partner->n_ != n_
                || !partner->built_)))
        throw std::invalid_argument(
            "CUDA DIIS requires matching spin workspaces");
    if (partner)
        partner->measure_error_(ctx, *other);
    auto& scf = ws;
    if (scf.n <= 0 || !built_)
        return;
    measure_error_(ctx, ws);
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto handle = static_cast<cublasHandle_t>(cublas_handle_);
    const int n = scf.n;
    const int nn = n * n;
    const work_t one = work_t(1);
    const work_t zero = work_t(0);
    // ── Push history + Pulay extrapolation (CPU: iter >= diis_start) ──
    const int iter = ctx.step;
    if (iter >= start_iter_) {
        // Circular push of (F, e): overwrite oldest when full.
        int slot;
        if (hist_count_ < max_vectors_) {
            slot = (hist_start_ + hist_count_) % max_vectors_;
            ++hist_count_;
        } else {
            slot = hist_start_;
            hist_start_ = (hist_start_ + 1) % max_vectors_;
        }
        push_(ctx, ws, slot);
        if (partner)
            partner->push_(ctx, *other, slot);
        const int m = hist_count_;
        if (m >= 2) {
            // One dense contraction over physical history slots replaces
            // m(m+1)/2 synchronizing host-result DOT calls.
            check_blas(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, m, nn,
                                   &one, d_e_hist_, nn, d_e_hist_, nn, &zero,
                                   d_B_, m));
            if (partner) {
                check_blas(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, m,
                                       nn, &one, partner->d_e_hist_, nn,
                                       partner->d_e_hist_, nn, &one, d_B_, m));
                condition_joint_gram<<<1, 64, 0, stream>>>(d_B_, m);
            }
            auto solver = static_cast<cusolverDnHandle_t>(cusolver_handle_);
            if (!partner && scf.orthonormal_diis()) {
                normalize_gram<<<1, 64, 0, stream>>>(d_B_, m);
                ATV_CUDA_CHECK(cudaGetLastError());
            }
            cuda::linalg::solve_pulay(solver, stream, d_B_, d_pulay_, d_c_,
                                      d_solver_work_, d_pivots_, d_info_, m,
                                      slot);
            check_blas(cublasDgemv(
                handle, CUBLAS_OP_N, nn, m, &one, d_F_hist_, nn, d_c_, 1, &zero,
                scf.orthonormal_diis() ? scf.F_prime : scf.work, 1));
            if (partner)
                check_blas(cublasDgemv(handle, CUBLAS_OP_N, nn, m, &one,
                                       partner->d_F_hist_, nn, d_c_, 1, &zero,
                                       other->work, 1));
        }
        if (polishing) {
            // The history slot still holds the Fock matrix before mixing.
            const auto restore = [&](const DIISMixer& mixer,
                                     SCFWorkspace& spin) {
                copy_if_polishing<<<cuda::grid_size(nn, cuda::kDefaultBlock),
                                    cuda::kDefaultBlock, 0, stream>>>(
                    polishing, mixer.d_F_hist_ + static_cast<size_t>(slot) * nn,
                    spin.orthonormal_diis() ? spin.F_prime : spin.work, nn);
            };
            restore(*this, scf);
            if (partner)
                restore(*partner, *other);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
    }
    finish_(ctx, ws, polishing);
    if (partner)
        partner->finish_(ctx, *other, polishing);
}

void DIISMixer::finish_(const SolverContext& ctx, SCFWorkspace& scf,
                        const int* polishing) {
    const int n = scf.n;
    const int iter = ctx.step;
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto handle = static_cast<cublasHandle_t>(cublas_handle_);
    transform_fock_(ctx, scf);

    // ── Level shift on F′ only (energy keeps unshifted F in work) ────
    // F′ += λ(I − P′_occ), P′_occ = C′_occ C′_occᵀ from previous diagonalize.
    // Skipped on step 0 (no C′) and |λ| ≤ 1e-4 (threshold).
    if (std::abs(level_shift_) > 1e-4 && iter > 0 && scf.C_prime
        && scf.n_occ > 0) {
        const prec_t lambda = static_cast<prec_t>(level_shift_);
        int dblocks = cuda::grid_size(n, cuda::kDefaultBlock);
        add_diagonal_kernel<<<dblocks, cuda::kDefaultBlock, 0, stream>>>(
            scf.H, lambda, n);
        ATV_CUDA_CHECK(cudaGetLastError());
        const work_t neg_lambda = static_cast<work_t>(-level_shift_);
        const work_t one_b = work_t(1);
        check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, n, n,
                                scf.n_occ, &neg_lambda, scf.C_prime, n,
                                scf.C_prime, n, &one_b, scf.H, n));
        if (polishing)
            copy_if_polishing<<<cuda::grid_size(n * n, cuda::kDefaultBlock),
                                cuda::kDefaultBlock, 0, stream>>>(
                polishing, scf.F_prime, scf.H, n * n);
    }
}

void DIISMixer::destroy() {
    if (cublas_handle_) {
        cublasDestroy(static_cast<cublasHandle_t>(cublas_handle_));
        cublas_handle_ = nullptr;
    }
    cudaFree(d_F_hist_);
    d_F_hist_ = nullptr;
    cudaFree(d_e_hist_);
    d_e_hist_ = nullptr;
    cudaFree(d_err_);
    d_err_ = nullptr;
    cudaFree(d_temp1_);
    d_temp1_ = nullptr;
    cudaFree(d_temp2_);
    d_temp2_ = nullptr;
    if (cusolver_handle_) {
        cusolverDnDestroy(static_cast<cusolverDnHandle_t>(cusolver_handle_));
        cusolver_handle_ = nullptr;
    }
    cudaFree(d_pulay_);
    d_pulay_ = nullptr;
    cudaFree(d_solver_work_);
    d_solver_work_ = nullptr;
    cudaFree(d_pivots_);
    d_pivots_ = nullptr;
    cudaFree(d_info_);
    d_info_ = nullptr;
    cudaFree(d_B_);
    d_B_ = nullptr;
    cudaFree(d_c_);
    d_c_ = nullptr;
    hist_count_ = 0;
    hist_start_ = 0;
    n_ = 0;
    built_ = false;
}

} // namespace internal
} // namespace scf
} // namespace cuda
} // namespace ATV
