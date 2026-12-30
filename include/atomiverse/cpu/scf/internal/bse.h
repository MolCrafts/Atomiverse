/// @file cpu/scf/internal/bse.h
/// @brief Dense BSE response in the input pair order.
#pragma once

#include "atomiverse/cpu/scf/internal/tdhf_pack.h"

namespace ATV::cpu::scf::internal
{
/// Solve (A+B, A-B) in Ha, or A alone for empty minus. Full roots must
/// exceed the specified stability floor on squared energies [Ha²].
TDHFPack::Roots bse_roots(const RealMatrix& plus, const RealMatrix& minus, int roots, double omega2_floor);

/// Occupied prefix shared by spectral screening and the transition dipoles.
int singlet_occupied(const SlaterDeterminant& det);

/// Static singlet A+B and A-B from exact MO integrals and QP energies [Ha].
/// TDA returns only A. Composite index a*n_occ+i matches restricted TDHF.
std::pair<RealMatrix, RealMatrix> singlet_blocks(const xt::xtensor<double, 4>& eri, const std::vector<double>& eps,
                                                 int n_occ, bool tda);
} // namespace ATV::cpu::scf::internal
