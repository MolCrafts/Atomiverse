/// @file cuda/scf/uhf_fock.cu
/// @brief Device UHF Fock: s/p integrals + V^σ = J[Pα+Pβ] − K[P^σ].
///
/// The (ik|jl) index matches `build_G_kernel` in rhf_fock.cu so the
/// closed-shell reduction is the RHF factor ½ Pij Pkl − ¼ Pik Pjl when Pα =
/// Pβ = P/2.

#ifdef ATV_HAS_HF

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/scf/internal/uhf_fock.cuh"

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/scf/internal/dense_eri.h"
#include "cublas_dispatch.cuh"

#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace ATV {
namespace cuda {
namespace scf {
namespace internal {
namespace {

/// F^σ_ij = H_ij + Σ_kl (ij|kl)(Pα+Pβ)_kl − Σ_kl (ik|jl) P^σ_kl.
__global__ void uhf_build_fock_kernel(prec_t* __restrict__ Fa,
                                      prec_t* __restrict__ Fb,
                                      const prec_t* __restrict__ H,
                                      const prec_t* __restrict__ Pa,
                                      const prec_t* __restrict__ Pb,
                                      const prec_t* __restrict__ ERI, int n) {
    const int total = n * n;
    const int n2 = n * n;
    const int n3 = n2 * n;
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int ij = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         ij < total; ij += stride) {
        const int j = ij / n;
        const int i = ij - j * n;
        work_t jtot = work_t(0);
        work_t ka = work_t(0);
        work_t kb = work_t(0);
        for (int l = 0; l < n; ++l) {
            const int base_ij_l = i + j * n + l * n3;
            for (int k = 0; k < n; ++k) {
                const work_t pa = static_cast<work_t>(Pa[k + l * n]);
                const work_t pb = static_cast<work_t>(Pb[k + l * n]);
                const work_t eri_j =
                    static_cast<work_t>(ERI[base_ij_l + k * n2]);
                const work_t eri_k =
                    static_cast<work_t>(ERI[i + k * n + j * n2 + l * n3]);
                jtot += (pa + pb) * eri_j;
                ka += pa * eri_k;
                kb += pb * eri_k;
            }
        }
        const work_t h = static_cast<work_t>(H[ij]);
        Fa[ij] = static_cast<prec_t>(h + jtot - ka);
        Fb[ij] = static_cast<prec_t>(h + jtot - kb);
    }
}

} // namespace

UHFFockDevice::UHFFockDevice(int n_shells, int n_ao, int n_prim,
                             const double* alpha_mol, const double* coeff_mol,
                             const int* L_mol, const int* atom_of_mol,
                             int n_alpha, int n_beta)
    : integrals_(n_shells, n_ao, n_prim, alpha_mol, coeff_mol, L_mol,
                 atom_of_mol, n_alpha),
      n_ao_(n_ao), n_alpha_(n_alpha), n_beta_(n_beta) {
    const int max_l = *std::max_element(L_mol, L_mol + n_shells);
    if (max_l > 1)
        throw std::invalid_argument(
            "cuda::scf::UHF: missing kernel launch_eri_sp for angular momentum "
            "l="
            + std::to_string(max_l) + ". Use cpu::scf::UHF.");
}

void UHFFockDevice::build(const SolverContext& ctx, SCFWorkspace& ws,
                          UhfBeta& beta) {
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    const int n = n_ao_;
    require_dense_eri_index_range(n);
    if (n_alpha_ < 0 || n_alpha_ > n || n_beta_ < 0 || n_beta_ > n) {
        throw std::invalid_argument(
            "cuda::scf::UHF: each spin occupation must lie in [0,n_ao] (n_ao="
            + std::to_string(n) + ", n_alpha=" + std::to_string(n_alpha_)
            + ", n_beta=" + std::to_string(n_beta_) + ").");
    }
    integrals_.build(ctx, ws);
    beta.n_occ = n_beta_;
    const std::size_t bytes = static_cast<std::size_t>(n) * n * sizeof(prec_t);
    for (auto* matrix : {&beta.H, &beta.P, &beta.P_old, &beta.C, &beta.C_prime,
                         &beta.work, &beta.F_prime, &d_temp_})
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(matrix, bytes));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&beta.eig, n * sizeof(prec_t)));
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("UHF: failed to create cuBLAS handle");
    cublas_handle_ = handle;
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("UHF: failed to set cuBLAS stream");
}

void UHFFockDevice::refresh(const SolverContext& ctx, const Box& box,
                            SCFWorkspace& ws, EriPairOrder& order,
                            const double* positions_bohr, int* first_error) {
    integrals_.refresh(ctx, box, ws, order, positions_bohr, first_error);
}

void UHFFockDevice::step(const SolverContext& ctx, SCFWorkspace& ws,
                         UhfBeta& beta) {
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto handle = static_cast<cublasHandle_t>(cublas_handle_);
    cublasSetStream(handle, stream);
    cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
    const int n = ws.n;
    const int nn = n * n;
    const int threads = cuda::kDefaultBlock;
    const int blocks = cuda::grid_size(nn, threads);
    uhf_build_fock_kernel<<<blocks, threads, 0, stream>>>(
        ws.work, beta.work, ws.Hcore, ws.P, beta.P, ws.ERI, n);

    const work_t one = work_t(1);
    const work_t zero = work_t(0);
    auto to_prime = [&](prec_t* F, prec_t* Fp, prec_t* Hslot) {
        detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, F, n,
                     ws.X, n, &zero, d_temp_, n);
        detail::gemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, ws.X, n,
                     d_temp_, n, &zero, Fp, n);
        cudaMemcpyAsync(Hslot, Fp, static_cast<size_t>(nn) * sizeof(prec_t),
                        cudaMemcpyDeviceToDevice, stream);
    };
    to_prime(ws.work, ws.F_prime, ws.H);
    to_prime(beta.work, beta.F_prime, beta.H);
    (void)ctx;
}

void UHFFockDevice::destroy(SCFWorkspace& ws) {
    integrals_.destroy(ws);
    if (cublas_handle_) {
        cublasDestroy(static_cast<cublasHandle_t>(cublas_handle_));
        cublas_handle_ = nullptr;
    }
    cudaFree(d_temp_);
    d_temp_ = nullptr;
}

} // namespace internal
} // namespace scf
} // namespace cuda
} // namespace ATV

#endif
