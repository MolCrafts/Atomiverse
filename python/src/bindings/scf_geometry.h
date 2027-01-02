#pragma once

#include "atomiverse/cpu/scf/internal/basis_workspace.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace ATV::python
{

// A rigid translation preserves AO overlap. Compare the actual shell centers
// in Frame order as well as the species-dependent primitive exponents.
inline bool same_molecular_shell(const cpu::scf::native::Shell& solved, const cpu::scf::native::Shell& current)
{
    return solved.l == current.l && solved.cart == current.cart && solved.n_prim == current.n_prim &&
           std::equal(solved.alpha, solved.alpha + solved.n_prim, current.alpha) &&
           std::ranges::equal(solved.center, current.center, [](double center, double stored) {
               constexpr double kRounding = std::numeric_limits<StorageReal>::epsilon();
               return std::abs(center - stored) < 1e-8 + kRounding * std::abs(stored);
           });
}

} // namespace ATV::python
