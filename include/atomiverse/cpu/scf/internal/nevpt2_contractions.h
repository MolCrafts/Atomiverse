#pragma once
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include <span>

namespace ATV::cpu::scf::internal {
/// first holds (i b | c d) from CasscfCycle::casci, with core or active i
/// and AO indices b,c,d. h is already in the converged MO basis.
/// Strongly contracted correction [Ha] from converged CASSCF integrals, CI
/// (including nuclear repulsion) and contiguous core/active/virtual blocks.
double nevpt2_correction(const xt::xtensor<double, 2>& h,
                         std::span<const double> first, const CiSolution& ci,
                         int core, int active, double nuclear,
                         const xt::xtensor<double, 2>& coefficients);
} // namespace ATV::cpu::scf::internal
