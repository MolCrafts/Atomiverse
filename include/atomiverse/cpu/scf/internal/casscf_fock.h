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

} // namespace ATV::cpu::scf::internal
