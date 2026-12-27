/// @file cuda/scf/rhf_density.cu
/// @brief internal::RHFDensity: C = X*C', P = 2*C_occ*C_occ^T,
///        E = 0.5*Tr[(Hcore+F)*P]+V_nuc — fully on device (no D2H).

#ifdef ATV_HAS_HF

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/scf/internal/rhf_density.cuh"
#include "cublas_dispatch.cuh"

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/frame/types.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace ATV {

using cuda::prec_t;
using cuda::real_t;
using cuda::work_t;

namespace cuda {
namespace scf {
namespace internal {

// First-order eigenspace correction in the orthonormal basis. A tiny
// occupied-virtual residual can be amplified twice by X in the AO density.
static __global__ void orbital_rotation(double* rotation, const double* eig,
                                        int occupied, int virtuals) {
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
static __global__ void damp_response_density(double* density, const double* old,
                                             const double* residual, int nn) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nn && *residual < 1e-12)
        density[i] = old[i] + (density[i] - old[i]) / 16.;
}

/// energy_ev = (0.5 * dot + V_nuc) * Ha→eV.
/// Prefer `d_V_nuc` (device s/p path — no mid-SCF scientific D2H). Host-fill
/// path passes nullptr and uses the by-value fallback.
__global__ void write_rhf_energy_ev_kernel(prec_t* __restrict__ energy_ev,
                                           const prec_t* __restrict__ dot_HFP,
                                           const double* __restrict__ d_V_nuc,
                                           double V_nuc_host, prec_t ha2ev) {
    const double vn = d_V_nuc ? *d_V_nuc : V_nuc_host;
    const prec_t e_ha = prec_t(0.5) * (*dot_HFP) + static_cast<prec_t>(vn);
    *energy_ev = e_ha * ha2ev;
}

void RHFDensity::build(const SolverContext& ctx, SCFWorkspace& ws) {
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto& scf = ws;
    int n = scf.n;

    scf.n_occ = n_occ_;

    ATV::cuda::device_malloc(&d_HplusF_, n * n * sizeof(prec_t));

    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetStream(handle, stream);
    // Device pointer mode: dot result stays on GPU (no implicit D2H).
    cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE);
    cublas_handle_ = handle;
}

void RHFDensity::step(const SolverContext& ctx, SCFWorkspace& ws) {
    auto& scf = ws;
    if (scf.converged)
        return;

    auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto handle = static_cast<cublasHandle_t>(cublas_handle_);
    detail::bind_stream(handle, ctx);
    int n = scf.n;
    int nn = n * n;

    cudaMemcpyAsync(scf.C_prime, scf.C, nn * sizeof(prec_t),
                    cudaMemcpyDeviceToDevice, stream);

    // gemm needs host-side alpha/beta scalars — cublas device pointer mode
    // only applies to result of reductions; alpha/beta stay host for gemm.
    // Temporarily switch to HOST for gemm constants, then back to DEVICE.
    cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
    prec_t one = prec_t(1);
    prec_t zero = prec_t(0);
    if (scf.orthonormal_diis() || scf.device_sp_shells) {
        // A few ulps of lost orthogonality in a deep core orbital can move
        // the energy by more than the SCF tolerance. One Newton polar step
        // squares the orthogonality defect without changing the eigenspace.
        const prec_t half_neg = -0.5, three_halves = 1.5;
        detail::gemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, scf.C, n,
                     scf.C, n, &zero, d_HplusF_, n);
        detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &half_neg,
                     scf.C, n, d_HplusF_, n, &three_halves, scf.C_prime, n);
        if (n_occ_ > 0 && n_occ_ < n) {
            // H is the same (possibly DIIS-extrapolated) matrix just
            // diagonalized. Reuse the outgoing eigenvector storage for H C_o.
            const int v = n - n_occ_;
            const double* cv = scf.C_prime + n * n_occ_;
            detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n_occ_, n, &one,
                         scf.H, n, scf.C_prime, n, &zero, scf.C, n);
            detail::gemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, v, n_occ_, n, &one,
                         cv, n, scf.C, n, &zero, d_HplusF_, v);
            orbital_rotation<<<(v * n_occ_ + 127) / 128, 128, 0, stream>>>(
                d_HplusF_, scf.eig, n_occ_, v);
            detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n_occ_, v, &one,
                         cv, n, d_HplusF_, v, &one, scf.C_prime, n);
        }
    }
    detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, scf.X, n,
                 scf.C_prime, n, &zero, scf.C, n);

    cudaMemcpyAsync(scf.P_old, scf.P, nn * sizeof(prec_t),
                    cudaMemcpyDeviceToDevice, stream);
    prec_t two = prec_t(2);
    detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n_occ_, &two, scf.C, n,
                 scf.C, n, &zero, scf.P, n);

    if (scf.polar_response && ctx.step > 0)
        damp_response_density<<<cuda::grid_size(nn, cuda::kDefaultBlock),
                                cuda::kDefaultBlock, 0, stream>>>(
            scf.P, scf.P_old, scf.d_residual, nn);

    // Hcore + F → d_HplusF_
    cudaMemcpyAsync(d_HplusF_, scf.Hcore, nn * sizeof(prec_t),
                    cudaMemcpyDeviceToDevice, stream);
    detail::axpy(handle, nn, &one, scf.work, 1, d_HplusF_, 1);

    // E = 0.5 Tr[(Hcore+F)P] + V_nuc → frame energy [eV]. Prefer fully
    // device path (no host DOT sync) when d_scalar_scratch is available.
    if (ctx.frame.scalars) {
        if (scf.d_scalar_scratch) {
            cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE);
            // Orthonormal CDIIS keeps F(P_old) intact. Evaluate the physical
            // trace at that same density, before the extrapolated update.
            const auto* density = scf.orthonormal_diis() ? scf.P_old : scf.P;
            detail::dot(handle, nn, d_HplusF_, 1, density, 1,
                        scf.d_scalar_scratch);
            write_rhf_energy_ev_kernel<<<1, 1, 0, stream>>>(
                &ctx.frame.scalars->energy, scf.d_scalar_scratch, scf.d_V_nuc,
                scf.V_nuc, static_cast<prec_t>(units::kHartreeInEv));
            cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
        } else {
            // Host-fill path (no d_scalar_scratch): host DOT + host V_nuc.
            cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
            prec_t dot_val = 0;
            detail::dot(handle, nn, d_HplusF_, 1, scf.P, 1, &dot_val);
            prec_t energy_ha =
                prec_t(0.5) * dot_val + static_cast<prec_t>(scf.V_nuc);
            prec_t energy_ev =
                energy_ha * static_cast<prec_t>(units::kHartreeInEv);
            cudaMemcpyAsync(&ctx.frame.scalars->energy, &energy_ev,
                            sizeof(prec_t), cudaMemcpyHostToDevice, stream);
        }
    }
}

void RHFDensity::destroy(const SolverContext& /*ctx*/, SCFWorkspace& /*ws*/) {
    if (cublas_handle_) {
        cublasDestroy(static_cast<cublasHandle_t>(cublas_handle_));
        cublas_handle_ = nullptr;
    }
    cudaFree(d_HplusF_);
    d_HplusF_ = nullptr;
}

} // namespace internal
} // namespace scf
} // namespace cuda
} // namespace ATV

#endif // ATV_HAS_HF
