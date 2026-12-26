/// @file cpu/scf/internal/casscf_fock.h
/// @brief Closed-shell generalized Fock contraction for orbital rotations.
#pragma once

#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal {

/// @brief Contract active densities with MO integrals and a doubly occupied core.
/// @param h One-electron MO integrals [Ha].
/// @param g Chemist-ordered two-electron MO integrals [Ha].
/// @param one Spin-summed active one-particle density.
/// @param two Spin-summed active two-particle density.
/// @param core Number of doubly occupied inactive orbitals.
/// @return F [Ha] on the diagonal and between different orbital subspaces.
///         Unused within-subspace off-diagonal entries are zero.
xt::xtensor<double, 2> casscf_fock(const xt::xtensor<double, 2>& h,
                                   const xt::xtensor<double, 4>& g,
                                   const xt::xtensor<double, 2>& one,
                                   const xt::xtensor<double, 4>& two, int core);

/// @brief Fixed-CI diagonal orbital Hessian at the starting orbitals.
/// @param h_mo One-electron integrals [Ha].
/// @param g Chemist-ordered two-electron integrals [Ha].
/// @param act1 Spin-summed active one-particle density.
/// @param act2 Spin-summed active two-particle density.
/// @param F Generalized Fock matrix [Ha].
/// @param ncore Number of doubly occupied inactive orbitals.
/// @return Curvature [Ha] indexed by core and active orbital.
xt::xtensor<double, 2> casscf_core_active_curvature(
    const xt::xtensor<double, 2>& h_mo, const xt::xtensor<double, 4>& g,
    const xt::xtensor<double, 2>& act1, const xt::xtensor<double, 4>& act2,
    const xt::xtensor<double, 2>& F, int ncore);

} // namespace ATV::cpu::scf::internal
