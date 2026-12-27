/// @file cpu/scf/internal/tda_gradient.h
/// @brief **PRIVATE** analytic closed-shell CIS/TDA nuclear gradient workspace.
///
/// Excited-state force F_n = −∇_R (E_HF + ω_n) in eV/Å using skeleton
/// integral derivatives + unrelaxed CIS difference / transition densities
/// (Foresman et al.; Maurice & Head-Gordon). Orbital response via one
/// Z-vector solve on the link-08 singlet (A+B) kernel.
#pragma once

#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV {
namespace cpu {
namespace scf {
namespace internal {
class ExactJK;
class OrbitalHessian;
/// Solve the singlet orbital adjoint in virtual-major order.
RealVector cis_adjoint(const OrbitalHessian& oh, const RealVector& rhs);
/// Unrelaxed MO difference density for unit-normalized U(a,i).
RealMatrix cis_difference(const RealMatrix& u);

/// Extra AO densities for the single-pass derivative ERI contraction.
struct CisDerivative {
    RealMatrix relaxed;    ///< Symmetric relaxed difference density.
    RealMatrix transition; ///< Cv U Co^T for the unit-normalized root U.

    /// Extra coefficient of (ij|kl), averaged over all eight permutations.
    double weight(const xt::xtensor<double, 2>& ground, int i, int j, int k,
                  int l) const {
        const auto& t = transition;
        const auto& d = relaxed;
        const auto cross = [&](int a, int b, int c, int e) {
            return ground(a, b) * d(c, e) + d(a, b) * ground(c, e);
        };
        return 0.5
                   * (cross(i, j, k, l)
                      + (t(i, j) + t(j, i)) * (t(k, l) + t(l, k)))
               - 0.125 * (cross(i, k, j, l) + cross(i, l, j, k))
               - 0.25
                     * (t(i, k) * t(j, l) + t(k, i) * t(l, j)
                        + t(i, l) * t(j, k) + t(l, i) * t(k, j));
    }
};

/// @brief Analytic CIS/TDA nuclear forces on root `state` [eV/Å], length 3N.
/// @param frame Geometry [Å] (read-only positions).
/// @param pack  Integral pack at this geometry (one-electron data and shells).
/// @param jk Bare Coulomb cache in the working AO basis.
/// @param det   Converged closed-shell RHF determinant.
/// @param e_scf_ha SCF energy [Hartree] (for total-energy assembly only).
/// @param state 0-based TDA root index.
/// @return Force array fx0,fy0,fz0,... [eV/Å].
std::vector<double> tda_analytic_forces(const Frame& frame,
                                        const internal::IntegralView& pack,
                                        const ExactJK& jk,
                                        const SlaterDeterminant& det,
                                        double e_scf_ha, int state);

} // namespace internal
} // namespace scf
} // namespace cpu
} // namespace ATV
