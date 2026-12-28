/// @file cuda/xc/xc_pbe.cuh
/// @brief Real-space PBE-family XC mirroring the CPU point evaluator. Shared physical parameters select
///        PBE, PBEsol, revPBE, RPBE or PW86PBE without a separate grid pipeline.
#pragma once

#include "atomiverse/cpu/xc/xc_functional.h"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace ATV
{
namespace cuda
{
namespace xc
{

/// @brief Evaluate a closed-shell PBE-family XC potential (local part), energy
///        density, and GGA flux on the real grid.
///
/// The device energy channel is epsilon per electron; the CPU point kernel
/// reports f = rho * epsilon per volume. Potentials use the same convention.
/// Per grid point this implements the same functional as `cpu::xc::evaluate_xc(XCType::PBE, ρ/2,
/// ρ/2, σ/4, σ/4, σ/4)` with σ = |∇ρ|² — PBE exchange (κ = 0.804,
/// μ = 0.21951…) over a PW92 LSDA correlation base plus the PBE H gradient
/// correction. PBEsol changes mu/beta, revPBE changes kappa and RPBE uses
/// exponential exchange. PW86PBE uses original PW86 exchange, including the
/// small-density and small-gradient masks. The `ρ < 1e-12` cutoff zeroes every
/// output. Spin-unpolarized (ζ = 0 exactly, since ρ_α = ρ_β = ρ/2 bitwise): the
/// spin interpolation f(ζ), its derivative, ζ⁴ and dφ/dρ_σ all vanish
/// identically in IEEE arithmetic, so only the paramagnetic PW92 channel and
/// the φ = 1 PBE correlation survive — the same exact collapse the ζ = 0 VWN5
/// kernel documents in xc_lda.cuh, applied to the CPU's PBE branch term for
/// term.
///
/// The kernel fuses the two per-point pieces of `XCBuilder::step`'s GGA grid
/// loop: the `evaluate_xc` call and the flux assembly
/// `flux_d = (vσ_aa + ½ vσ_ab) ∂_d ρ`. The gradient arrays are OVERWRITTEN
/// in place with the flux (each thread reads its own three gradient values
/// before writing them), because after this kernel the divergence pass needs
/// only the flux — mirroring how the CPU reuses its scratch lifetime, with
/// three fewer nr-sized device buffers.
///
/// The output `d_vxc_r` is the LOCAL part v_ρ only; the caller subtracts the
/// divergence of the flux (`v_xc = v_ρ − ∇·flux`) after its own FFT pass,
/// exactly as `XCBuilder::step` does.
///
/// @param type PBE, PBEsol, RevPBE, RPBE or PW86PBE. Other functionals throw before
///        touching device outputs or launching work, including empty grids.
/// @param d_rho_r  Real-space total density ρ(r), nr reals [electrons/Bohr³].
/// @param d_gx_r   In: ∂ρ/∂x [Bohr⁻⁴]; out: flux_x = vσ_eff·∂ρ/∂x [Hartree·Bohr⁻¹·Bohr⁻³].
/// @param d_gy_r   In: ∂ρ/∂y; out: flux_y. Same units as @p d_gx_r.
/// @param d_gz_r   In: ∂ρ/∂z; out: flux_z. Same units as @p d_gx_r.
/// @param d_vxc_r  Output local v_ρ(r) = ∂f/∂ρ_α, nr reals [Hartree].
/// @param d_exc_r  Output ε_xc(r) per electron, nr reals [Hartree].
/// @param nr       Number of real-space grid points.
/// @param stream   CUDA stream (default stream if null).
void xc_pbe_grid(cpu::xc::XCType type, const double* d_rho_r, double* d_gx_r, double* d_gy_r, double* d_gz_r,
                 double* d_vxc_r, double* d_exc_r, int nr, cudaStream_t stream = nullptr);

/// PW differentiates the positive part of each spin density. RawFunctional
/// evaluates the supplied densities directly and returns both local
/// derivatives. GPW supplies prepared point densities and gradients of the
/// physical fields.
enum class SpinDensityPolicy
{
    PositivePart,
    RawFunctional
};

/// @brief Collinear spin-GGA PBE family on ρ_α(r), ρ_β(r) and spectral ∇ρ_σ.
///
/// Mirrors `cpu::xc::evaluate_xc(XCType::PBE, ρ_α, ρ_β, σ_αα, σ_αβ, σ_ββ)`
/// plus the spin flux assembly of `XCBuilder::step_spin`:
///   flux_α = 2 vσ_αα ∇ρ_α + vσ_αβ ∇ρ_β
///   flux_β = 2 vσ_ββ ∇ρ_β + vσ_αβ ∇ρ_α
/// Gradient arrays are OVERWRITTEN with the fluxes. Local v_ρ only — the
/// caller subtracts ∇·flux_σ after its own FFT pass. The default PositivePart
/// policy floors each spin density to 0 (PW FFT ringing), masks the local
/// derivative at nonpositive raw spins, and retains raw-gradient fluxes.
/// RawFunctional uses its inputs as supplied with unmasked local derivatives.
/// Native screens totals below 1e-12. LowDensity screens below 1e-15.
/// @param type PBE, PBEsol, RevPBE, RPBE or PW86PBE, checked before device work.
/// @param d_rho_a   Real-space α density [electrons/Bohr³].
/// @param d_rho_b   Real-space β density [electrons/Bohr³].
/// @param d_gax_r   In: ∂ρ_α/∂x; out: flux_α,x.
/// @param d_gay_r   In: ∂ρ_α/∂y; out: flux_α,y.
/// @param d_gaz_r   In: ∂ρ_α/∂z; out: flux_α,z.
/// @param d_gbx_r   In: ∂ρ_β/∂x; out: flux_β,x.
/// @param d_gby_r   In: ∂ρ_β/∂y; out: flux_β,y.
/// @param d_gbz_r   In: ∂ρ_β/∂z; out: flux_β,z.
/// @param d_vxc_a   Output local v_ρ^α(r) [Hartree].
/// @param d_vxc_b   Output local v_ρ^β(r) [Hartree].
/// @param d_exc_r   Output ε_xc(r) per electron [Hartree].
/// @param nr        Number of real-space grid points.
/// @param stream    CUDA stream (default stream if null).
/// @param policy    PW positive-part default or the GPW raw-functional contract.
/// @param endpoint Analytic point convention. LowDensity requires PBE.
void xc_pbe_spin_grid(cpu::xc::XCType type, const double* d_rho_a, const double* d_rho_b, double* d_gax_r,
                      double* d_gay_r, double* d_gaz_r, double* d_gbx_r, double* d_gby_r, double* d_gbz_r,
                      double* d_vxc_a, double* d_vxc_b, double* d_exc_r, int nr, cudaStream_t stream = nullptr,
                      SpinDensityPolicy policy = SpinDensityPolicy::PositivePart,
                      ATV::electronic::PbeEndpoint endpoint = ATV::electronic::PbeEndpoint::Native);

} // namespace xc
} // namespace cuda
} // namespace ATV
