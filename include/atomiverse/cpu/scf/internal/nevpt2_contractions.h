#pragma once
#include "atomiverse/cpu/scf/internal/ci_engine.h"

namespace ATV::cpu::scf::internal {
/// Strongly contracted correction [Ha] from converged CASSCF integrals, CI
/// (including nuclear repulsion) and contiguous core/active/virtual blocks.
double nevpt2_correction(const xt::xtensor<double, 2>& h,
                         const xt::xtensor<double, 4>& g, const CiSolution& ci,
                         int core, int active, double nuclear,
                         const xt::xtensor<double, 2>& coefficients);
} // namespace ATV::cpu::scf::internal
