/// @file cuda/scf/rhf_density.cu
/// @brief internal::RHFDensity: C = X*C', P = 2*C_occ*C_occ^T,
///        E = 0.5*Tr[(Hcore+F)*P]+V_nuc — fully on device (no D2H).

#ifdef ATV_HAS_HF

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/scf/internal/rhf_density.cuh"
#include "cublas_dispatch.cuh"

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace ATV::cuda::scf::internal
{
namespace
{
// First-order eigenspace correction in the orthonormal basis. A tiny
// occupied-virtual residual can be amplified twice by X in the AO density.
__global__ void orbital_rotation(double* rotation, const double* eig, int occupied, int virtuals)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= occupied * virtuals)
        return;
    const double gap = eig[k / virtuals] - eig[occupied + k % virtuals];
    // In a degenerate subspace the linearized rotation is undefined.
    rotation[k] = fabs(rotation[k]) < 1e-7 * fabs(gap) ? rotation[k] / gap : 0.;
}

// Once the physical commutator is small, average out roundoff from
// diagonalizing nearly degenerate occupied spaces. Only the AO density
// feeding the next Fock is damped. The orbital check and response still
// use the full, orthogonalized eigensolution.
__global__ void damp_response_density(double* density, const double* old, const double* residual, int nn)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nn && *residual < 1e-12)
        density[i] = old[i] + (density[i] - old[i]) / 16.;
}

/// energy_ev = (0.5 * dot + V_nuc) * Ha→eV.
__global__ void write_rhf_energy_ev_kernel(prec_t* __restrict__ energy_ev, const prec_t* __restrict__ dot_HFP,
                                           const double* __restrict__ d_V_nuc, prec_t ha2ev)
{
    const prec_t e_ha = static_cast<prec_t>(0.5) * (*dot_HFP) + static_cast<prec_t>(*d_V_nuc);
    *energy_ev = e_ha * ha2ev;
}
} // namespace

void RHFDensity::build(const SolverContext& ctx, SCFWorkspace& ws)
{
    auto* stream = static_cast<cudaStream_t>(ctx.stream);
    auto& scf = ws;
    int n = scf.n;

    scf.n_occ = n_occ_;

    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_HplusF_, n * n * sizeof(prec_t)));

    cublasHandle_t handle = nullptr;
    check_blas(cublasCreate(&handle));
    check_blas(cublasSetStream(handle, stream));
    // Device pointer mode: dot result stays on GPU (no implicit D2H).
    check_blas(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE));
    cublas_handle_ = handle;
}

void RHFDensity::step(const SolverContext& ctx, SCFWorkspace& ws)
{
    auto& scf = ws;

    auto* stream = static_cast<cudaStream_t>(ctx.stream);
    auto* handle = static_cast<cublasHandle_t>(cublas_handle_);
    int n = scf.n;
    int nn = n * n;

    ATV_CUDA_CHECK(cudaMemcpyAsync(scf.C_prime, scf.C, nn * sizeof(prec_t), cudaMemcpyDeviceToDevice, stream));

    // gemm needs host-side alpha/beta scalars — cublas device pointer mode
    // only applies to result of reductions; alpha/beta stay host for gemm.
    // Temporarily switch to HOST for gemm constants, then back to DEVICE.
    cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
    auto one = static_cast<prec_t>(1);
    auto zero = static_cast<prec_t>(0);
    if (scf.orthonormal_diis() || scf.device_sp_shells)
    {
        // A few ulps of lost orthogonality in a deep core orbital can move
        // the energy by more than the SCF tolerance. One Newton polar step
        // squares the orthogonality defect without changing the eigenspace.
        const prec_t half_neg = -0.5;
        const prec_t three_halves = 1.5;
        check_blas(
            detail::gemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, scf.C, n, scf.C, n, &zero, d_HplusF_, n));
        check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &half_neg, scf.C, n, d_HplusF_, n,
                                &three_halves, scf.C_prime, n));
        if (n_occ_ > 0 && n_occ_ < n)
        {
            // H is the same (possibly DIIS-extrapolated) matrix just
            // diagonalized. Reuse the outgoing eigenvector storage for H C_o.
            const int v = n - n_occ_;
            const double* cv = scf.C_prime + n * n_occ_;
            check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n_occ_, n, &one, scf.H, n, scf.C_prime, n,
                                    &zero, scf.C, n));
            check_blas(detail::gemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, v, n_occ_, n, &one, cv, n, scf.C, n, &zero,
                                    d_HplusF_, v));
            orbital_rotation<<<(v * n_occ_ + 127) / 128, 128, 0, stream>>>(d_HplusF_, scf.eig, n_occ_, v);
            check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n_occ_, v, &one, cv, n, d_HplusF_, v, &one,
                                    scf.C_prime, n));
        }
    }
    check_blas(
        detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, scf.X, n, scf.C_prime, n, &zero, scf.C, n));

    ATV_CUDA_CHECK(cudaMemcpyAsync(scf.P_old, scf.P, nn * sizeof(prec_t), cudaMemcpyDeviceToDevice, stream));
    auto two = static_cast<prec_t>(2);
    check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n_occ_, &two, scf.C, n, scf.C, n, &zero, scf.P, n));

    if (scf.polar_response && ctx.step > 0)
    {
        damp_response_density<<<cuda::grid_size(nn, cuda::kDefaultBlock), cuda::kDefaultBlock, 0, stream>>>(
            scf.P, scf.P_old, scf.d_residual, nn);
    }

    // Hcore + F → d_HplusF_
    ATV_CUDA_CHECK(cudaMemcpyAsync(d_HplusF_, scf.Hcore, nn * sizeof(prec_t), cudaMemcpyDeviceToDevice, stream));
    check_blas(detail::axpy(handle, nn, &one, scf.work, 1, d_HplusF_, 1));

    // E = 0.5 Tr[(Hcore+F)P] + V_nuc -> frame energy [eV], all on the device.
    if (ctx.frame.scalars)
    {
        check_blas(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE));
        // Orthonormal CDIIS keeps F(P_old) intact. Evaluate the physical
        // trace at that same density, before the extrapolated update.
        const auto* density = scf.orthonormal_diis() ? scf.P_old : scf.P;
        check_blas(detail::dot(handle, nn, d_HplusF_, 1, density, 1, scf.d_scalar_scratch));
        write_rhf_energy_ev_kernel<<<1, 1, 0, stream>>>(&ctx.frame.scalars->energy, scf.d_scalar_scratch, scf.d_V_nuc,
                                                        static_cast<prec_t>(units::kHartreeInEv));
        check_blas(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
    }
}

void RHFDensity::destroy()
{
    if (cublas_handle_)
    {
        cublasDestroy(static_cast<cublasHandle_t>(cublas_handle_));
        cublas_handle_ = nullptr;
    }
    cudaFree(d_HplusF_);
    d_HplusF_ = nullptr;
}

} // namespace ATV::cuda::scf::internal

#endif // ATV_HAS_HF
