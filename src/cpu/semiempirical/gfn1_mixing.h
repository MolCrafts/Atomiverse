#pragma once
#include <algorithm>
#include <cmath>

namespace ATV::cpu::semiempirical::internal {
inline constexpr int gfn1_max_history = 16;

// Bound Gram work (shells * depth²) by the quadratic charge-shift cost
// while retaining at least six residuals for small molecules.
inline int gfn1_history_depth(int shells) {
    return std::clamp(static_cast<int>(std::sqrt(shells)), 6, gfn1_max_history);
}
} // namespace ATV::cpu::semiempirical::internal
