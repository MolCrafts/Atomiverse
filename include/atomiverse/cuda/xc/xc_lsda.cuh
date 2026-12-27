/// @file cuda/xc/xc_lsda.cuh
/// @brief Real-space LSDA exchange-correlation on the plane-wave grid —
///        device kernel mirroring `cpu::pw::internal::XCBuilder::step(ws,
///        XCType::LSDA)`'s per-point XC evaluation.
#pragma once
#include "atomiverse/cpu/xc/xc_functional.h"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace ATV {
namespace cuda {
namespace xc {

/// @brief Evaluate the LSDA XC potential and energy density on the real grid.
///
/// The device energy channel is epsilon per electron; the CPU point kernel
/// reports f = rho * epsilon per volume. Potentials use the same convention.
/// Restricted Slater exchange + VWN5 correlation follow the molecular
/// BuiltinXc batch thresholds. VWN uses total density >= 1e-15 and Slater
/// uses half density > 1e-15 [electrons/Bohr³]. At ζ = 0 the VWN5 spin
/// interpolation f(ζ) and its derivative both vanish identically at ζ = 0
/// (f(0) = f'(0) = 0, ζ⁴ = 0), so the ferromagnetic and spin-stiffness Padé
/// channels drop out exactly and only the paramagnetic set is needed —
/// ε_c = F_P(x), v_c = ε_c − (x/6) F_P'(x) with x = √r_s.
///
/// This is NOT the σ = 0 limit of PBE: that limit uses PW92 correlation, which
/// no public `XCType` value selects, and disagrees with VWN5 by ~1e-4 Ha at
/// typical valence densities.
///
/// @param d_rho_r  Real-space total density ρ(r), nr reals [electrons/Bohr³].
/// @param d_vxc_r  Output V_xc(r) = ∂(ρ ε_xc)/∂ρ_α, nr reals [Hartree].
/// @param d_exc_r  Output ε_xc(r) per electron, nr reals [Hartree].
/// @param nr       Number of real-space grid points.
/// @param stream   CUDA stream (default stream if null).
void xc_lsda_grid(const double* d_rho_r, double* d_vxc_r, double* d_exc_r,
                  int nr, cudaStream_t stream = nullptr);

namespace internal {
// Same units as xc_lsda_grid, with XCBuilder's 1e-12 vacuum cutoff.
void xc_lsda_pw_grid(cpu::xc::XCType type, const double* rho, double* v,
                     double* eps, int nr, cudaStream_t stream = nullptr);
} // namespace internal

/// @brief Collinear LSDA XC on spin densities ρ_α(r), ρ_β(r).
///
/// Mirrors `XCBuilder::step_spin`: for a nonpositive channel use the tangent
/// of the selected local energy at zero, including its majority derivative.
/// Both potentials differentiate the signed densities. The energy denominator
/// is D = max(ρ_α, 0) + max(ρ_β, 0); D < 1e-12 gives zero outputs.
///
/// @param type Slater with VWN5 (LSDA) or PZ81.
/// @param d_rho_a  Real-space α density, nr reals [electrons/Bohr³].
/// @param d_rho_b  Real-space β density, nr reals [electrons/Bohr³].
/// @param d_vxc_a  Output V_xc^α(r), nr reals [Hartree].
/// @param d_vxc_b  Output V_xc^β(r), nr reals [Hartree].
/// @param d_exc_r  Output ε_xc(r) per electron, nr reals [Hartree].
/// @param nr       Number of real-space grid points.
/// @param stream   CUDA stream (default stream if null).
void xc_lsda_spin_grid(cpu::xc::XCType type, const double* d_rho_a,
                       const double* d_rho_b, double* d_vxc_a, double* d_vxc_b,
                       double* d_exc_r, int nr, cudaStream_t stream = nullptr);

/// @brief Stage-1 partial count of the `xc_energy` reduction — the required
///        length (in doubles) of the caller-owned scratch buffer.
inline constexpr int kXcEnergyPartials = 256;

/// @brief Accumulate the XC energy E_xc = dV · Σ_i ρ(r)_i ε_xc(r)_i.
///
/// Mirrors the E_xc accumulation in `cpu::pw::internal::XCBuilder`'s grid loop,
/// where the volume element is dV = Ω/nr. The reduction is a **fixed-grid**
/// two-stage tree (`kXcEnergyPartials` blocks × 256 threads, grid-stride), so
/// the summation partition — and therefore the result — is bitwise
/// reproducible run-to-run for a given `nr`. The previous `atomicAdd` form was
/// not. The CPU accumulates `ρ·ε_xc·dV` per point while this scales the total
/// once; both agree to rounding, and neither is bit-identical to the other
/// (serial vs tree summation, ~1e-16 relative).
///
/// @param d_rho_r  Real-space density ρ(r), nr reals (device).
/// @param d_exc_r  Per-electron XC energy density ε_xc(r), nr reals (device).
/// @param nr       Number of real-space grid points.
/// @param dV       Volume element Ω/nr [Bohr³].
/// @param d_Exc    Output scalar E_xc [Hartree], 1 double (device).
///                 Overwritten.
/// @param d_scratch Caller-owned staging buffer, `kXcEnergyPartials` doubles
///                 (device). Contents are clobbered. Explicit rather than a
///                 hidden `__device__` global so the launcher stays reentrant
///                 across streams and allocates nothing per call.
/// @param stream   CUDA stream (default stream if null).
void xc_energy(const double* d_rho_r, const double* d_exc_r, int nr, double dV,
               double* d_Exc, double* d_scratch, cudaStream_t stream = nullptr);

/// @brief Collinear E_xc = dV · Σ_i [max(ρ_α, 0) + max(ρ_β, 0)]_i ε_xc(r)_i.
void xc_energy_spin(const double* d_rho_a, const double* d_rho_b,
                    const double* d_exc_r, int nr, double dV, double* d_Exc,
                    double* d_scratch, cudaStream_t stream = nullptr);

/// @brief Collinear double-counting dV Σᵢ (ρ_α,ᵢ V_α,ᵢ + ρ_β,ᵢ V_β,ᵢ).
///
/// Mirrors `ws.e_xc_int_spin` in `XCBuilder::step_spin`. Real-space grids
/// give ∫(ρ_α V_xc^α + ρ_β V_xc^β) dV with dV = Ω/N. Interleaved G-sphere
/// coefficients (re, im pairs, `nr` = 2·count, `dV` = Ω) give the same
/// integral by Parseval, Ω Σ_G Re[ρ_σ(G)* V_σ(G)], when the sphere lists
/// both G and −G.
/// @param d_rho_a, d_rho_b Spin densities, same layout as the potentials.
/// @param d_vxc_a, d_vxc_b Spin XC potentials [Ha].
/// @param nr Number of doubles per array.
/// @param dV Weight per entry [Bohr³].
/// @param d_e_xc_int Device scalar output [Ha].
/// @param d_scratch Reduction scratch of the restricted reductions' size.
/// @param stream Launch stream.
void xc_int_spin(const double* d_rho_a, const double* d_rho_b,
                 const double* d_vxc_a, const double* d_vxc_b, int nr,
                 double dV, double* d_e_xc_int, double* d_scratch,
                 cudaStream_t stream = nullptr);

} // namespace xc
} // namespace cuda
} // namespace ATV
