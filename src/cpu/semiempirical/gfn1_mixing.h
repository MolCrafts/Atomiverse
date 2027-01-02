#pragma once
#include <algorithm>
#include <cmath>

namespace ATV::cpu::semiempirical::internal
{
inline constexpr int gfn1_max_history = 16;

// Partition only the predictor. For each orbital keep
// enough partners that the omitted sum of squared overlaps on its right
// is at most one percent. Full refinement always restores the entire S.
inline constexpr double gfn1_predictor_tail_weight = 0.01;

// Bound Gram work (shells * depth²) by the quadratic charge-shift cost
// while retaining at least six residuals for small molecules.
inline int gfn1_history_depth(int shells)
{
    return std::clamp(static_cast<int>(std::sqrt(shells)), 6, gfn1_max_history);
}
} // namespace ATV::cpu::semiempirical::internal
