#pragma once
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include <span>

namespace ATV::cpu::scf::internal
{
/// @brief Upper triangle of the contracted correction in the selected CI basis [Ha].
/// Each row of roots holds one contiguous CI eigenvector. dm is the ensemble active density.
xt::xtensor<double, 2> nevpt2_matrix(const xt::xtensor<double, 2>& h, std::span<const double> first,
                                     const CiSolution& ci, int core, int active, double nuclear,
                                     const xt::xtensor<double, 2>& coefficients, bool packed,
                                     const xt::xtensor<double, 2>& dm, const xt::xtensor<double, 2>& roots,
                                     std::span<const double> energies);

/// @brief Add one spatial occupation after summing all spins. Reuse the moment row for reciprocal gaps.
void add_dyall_pattern(xt::xtensor<double, 2>& correction, std::span<const double> energies, double shift,
                       std::span<const double> gram, std::span<double> moments);

/// first holds (i b | c d) from CasscfCycle::casci, with core or active i
/// and AO indices b,c,d (triangular c >= d if packed). h is already in the converged MO basis.
/// Strongly contracted correction [Ha] from converged CASSCF integrals, CI
/// (including nuclear repulsion) and contiguous core/active/virtual blocks.
double nevpt2_correction(const xt::xtensor<double, 2>& h, std::span<const double> first, const CiSolution& ci, int core,
                         int active, double nuclear, const xt::xtensor<double, 2>& coefficients, bool packed = false);
} // namespace ATV::cpu::scf::internal
