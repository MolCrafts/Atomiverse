/// @brief Spin coupling and finite nuclear attraction for kinetically balanced spinors.
#pragma once
#include "atomiverse/cpu/scf/internal/complex_ghf.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include <map>
#include <utility>

namespace ATV::cpu::scf::internal
{
/// Working spin AOs (alpha followed by beta) to normalized j-spinors.
ComplexMatrix dhf_spinors(const IntegralView& ints);
/// Return V and the unscaled small-component attraction in the same spinor basis.
std::pair<ComplexMatrix, ComplexMatrix> dhf_attraction(const IntegralView& ints, const ComplexMatrix& u,
                                                       const std::map<int, double>& exponents);
} // namespace ATV::cpu::scf::internal
