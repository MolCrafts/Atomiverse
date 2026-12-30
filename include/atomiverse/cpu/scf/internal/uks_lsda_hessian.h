/// @file
/// @brief Static spin-coupled response of a molecular LSDA determinant.
#pragma once
#include <span>

#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf::internal
{
class BeckeGrid;

// Contract point-major spin density variations with the signed weighted
// aa, ab, bb kernel in place, one column per perturbation.
void apply_spin_kernel(std::span<const std::array<double, 3>> kernel, RealMatrix& alpha, RealMatrix& beta);

xt::xtensor<double, 2> uks_lsda_hessian(IntegralView pack, const ExactJK& jk, const SlaterDeterminant& det,
                                        const MolecularGrid& grid, const BeckeGrid* becke, double memory_mb);
} // namespace ATV::cpu::scf::internal
