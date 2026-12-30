/// @file cpu/scf/internal/mp2_gradient.h
/// @brief **PRIVATE** RMP2 / UMP2 analytic nuclear gradient workspace.
///
/// Builds the MP2 Lagrangian densities (unrelaxed 1-RDM + non-separable 2-RDM
/// from T₂, Z-vector orbital response) and contracts with skeleton integral
/// derivatives. Closed-shell and unrestricted.
///
/// Scope: canonical RMP2 / UMP2, no frozen core, no RI, Cartesian AO packs
/// (STO-3G / Pople).
#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf::internal
{

/// @brief Spin-adapted non-separable AO pair density for dense ERI contraction.
/// @param t2 Dimensionless canonical doubles amplitudes [i,j,a,b].
/// @param Co Occupied AO coefficients [p,i].
/// @param Cv Virtual AO coefficients [p,a].
/// @return Pair-symmetrized density [p,q,r,s].
xt::xtensor<double, 4> mp2_pair_density(const xt::xtensor<double, 4>& t2, const RealMatrix& Co, const RealMatrix& Cv);

/// @brief Pair-symmetrized opposite-spin AO density [p,q,r,s].
/// @param t2 Dimensionless doubles [iα,jβ,aα,bβ].
/// @param Co Occupied alpha coefficients.
/// @param Cv Virtual alpha coefficients.
/// @param Co2 Occupied beta coefficients.
/// @param Cv2 Virtual beta coefficients.
/// @return Density with alpha on the first AO pair.
xt::xtensor<double, 4> ump2_pair_density(const xt::xtensor<double, 4>& t2, const RealMatrix& Co, const RealMatrix& Cv,
                                         const RealMatrix& Co2, const RealMatrix& Cv2);

/// @brief Minimum-norm UMP2 Z-vector for the signed orbital Hessian.
/// @param Aplus Symmetric UHF orbital Hessian [Hartree].
/// @param rhs Negative orbital gradient [Hartree].
/// @return Dimensionless orbital response.
/// @throws std::runtime_error if a free rotation has a nonzero gradient.
RealVector ump2_orbital_response(const RealMatrix& Aplus, const RealVector& rhs);

/// @brief Analytic RMP2 nuclear forces [eV/Å] on the total MP2 energy
///        E_HF + E_corr.
/// @param frame     Geometry [Å] (read-only positions).
/// @param pack      Integral pack with dense ERI materialized.
/// @param det       Converged closed-shell RHF determinant.
/// @param e_scf_ha  HF energy [Hartree].
/// @param e_corr_ha MP2 correlation energy [Hartree] (for result.energy).
/// @return Forces [eV/Å] and total MP2 energy [eV].
/// @throws std::invalid_argument on open-shell / empty ERI / n_virt=0 /
///         frozen-core requests (caller must pass a full-valence reference).
GradientResult mp2_analytic_forces(const Frame& frame, const internal::IntegralView& pack, const SlaterDeterminant& det,
                                   double e_scf_ha, double e_corr_ha);

/// @brief Analytic UMP2 nuclear forces [eV/Å] on E_UHF + E_corr.
/// @param frame     Geometry [Å] (read-only positions).
/// @param pack      Integral pack with dense ERI materialized.
/// @param det       Converged unrestricted UHF determinant.
/// @param e_scf_ha  UHF energy [Hartree].
/// @param e_corr_ha UMP2 correlation energy [Hartree] (for result.energy).
/// @return Forces [eV/Å] and total UMP2 energy [eV].
/// @throws std::invalid_argument on restricted / empty ERI / spherical /
///         missing virtual on either spin.
GradientResult ump2_analytic_forces(const Frame& frame, const internal::IntegralView& pack,
                                    const SlaterDeterminant& det, double e_scf_ha, double e_corr_ha);

} // namespace ATV::cpu::scf::internal
