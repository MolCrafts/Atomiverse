/// @file cpu/semiempirical/internal/dftb_gamma.h
/// @brief Hubbard derivatives of the short-range SCC kernel.
#pragma once

#include "atomiverse/core/units.h"
#include "atomiverse/semiempirical/internal/dftb_gamma.h"

namespace ATV::cpu::semiempirical::internal::dftb_gamma
{
using namespace ATV::semiempirical::internal::dftb_gamma;

/// Stable step [Ha] for real central-difference ∂/∂U_A on the hetero branch.
///
/// The unequal-exponent kernel combines the cancelling terms for small
/// exponent differences. The step here sets the accuracy of the Hubbard
/// derivative independently of that expansion.
inline double hubbard_fd_step_ha(double ua_ha) { return std::max(2.0e-3 * std::max(ua_ha, 1.0e-3), 5.0e-4); }

/// ∂γ_same/∂U at equal Hubbard U (both arguments move together) [a.u.].
/// Used via symmetry: ∂γ/∂U_A |_{U_A=U_B} = ½ ∂γ_same/∂U.
inline double dgamma_same_dU_au(double r_bohr, double u_ha)
{
    if (r_bohr < kTolSameDist)
        return 1.0;
    const double h = hubbard_fd_step_ha(u_ha);
    // Equal-U path only (both args shift).
    const double gp = gamma_au(r_bohr, u_ha + h, u_ha + h);
    const double gm = gamma_au(r_bohr, u_ha - h, u_ha - h);
    return (gp - gm) / (2.0 * h);
}

inline double d2gamma_same_dU_dr_au(double r_bohr, double u_ha)
{
    if (r_bohr < kTolSameDist)
        return 0.0;
    const double h = hubbard_fd_step_ha(u_ha);
    const double dgp = dgamma_dr_au(r_bohr, u_ha + h, u_ha + h);
    const double dgm = dgamma_dr_au(r_bohr, u_ha - h, u_ha - h);
    return (dgp - dgm) / (2.0 * h);
}

/// ∂γ/∂U_A [dimensionless in a.u.] with U_B held fixed.
inline double dgamma_dUa_au(double r_bohr, double ua_ha, double ub_ha)
{
    if (r_bohr < kTolSameDist)
        return 1.0; // γ_AA = U_A
    if (std::abs(ua_ha - ub_ha) < kMinHubDiff)
    {
        // Symmetric equal-U surface: each argument owns half the slope.
        return 0.5 * dgamma_same_dU_au(r_bohr, 0.5 * (ua_ha + ub_ha));
    }
    const double h = hubbard_fd_step_ha(ua_ha);
    const double gp = gamma_au(r_bohr, ua_ha + h, ub_ha);
    const double gm = gamma_au(r_bohr, ua_ha - h, ub_ha);
    return (gp - gm) / (2.0 * h);
}

/// ∂²γ/(∂U_A ∂R) [1/Bohr] with U_B fixed.
inline double d2gamma_dUa_dr_au(double r_bohr, double ua_ha, double ub_ha)
{
    if (r_bohr < kTolSameDist)
        return 0.0;
    if (std::abs(ua_ha - ub_ha) < kMinHubDiff)
        return 0.5 * d2gamma_same_dU_dr_au(r_bohr, 0.5 * (ua_ha + ub_ha));
    const double h = hubbard_fd_step_ha(ua_ha);
    const double dgp = dgamma_dr_au(r_bohr, ua_ha + h, ub_ha);
    const double dgm = dgamma_dr_au(r_bohr, ua_ha - h, ub_ha);
    return (dgp - dgm) / (2.0 * h);
}

/// Γ_AB = ∂γ/∂q_A = (∂γ/∂U_A) U^d_A [eV/e].
inline double gamma_charge_eV(double r_A, double ua_eV, double ub_eV, double uda_eV)
{
    if (r_A < 1e-12)
        return uda_eV;
    const double r = r_A * units::kAngstromInBohr;
    const double ua = ua_eV * units::kEvInHartree;
    const double ub = ub_eV * units::kEvInHartree;
    // ∂γ_eV/∂U_eV = ∂γ_Ha/∂U_Ha
    return dgamma_dUa_au(r, ua, ub) * uda_eV;
}

/// ∂Γ_AB/∂R = ∂²γ/(∂q_A ∂R) [eV/(e·Å)].
inline double gamma_charge_dr_eV(double r_A, double ua_eV, double ub_eV, double uda_eV)
{
    if (r_A < 1e-12)
        return 0.0;
    const double r = r_A * units::kAngstromInBohr;
    const double ua = ua_eV * units::kEvInHartree;
    const double ub = ub_eV * units::kEvInHartree;
    // ∂²γ_eV/(∂U_eV ∂R_Å) = ∂²γ_Ha/(∂U_Ha ∂R_Bohr) * (dR_Bohr/dR_Å)
    return d2gamma_dUa_dr_au(r, ua, ub) * units::kAngstromInBohr * uda_eV;
}

} // namespace ATV::cpu::semiempirical::internal::dftb_gamma
