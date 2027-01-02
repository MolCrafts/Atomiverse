#pragma once

#include <algorithm>
#include <vector>

#include "atomiverse/cpu/electronic/k_points.h"

namespace ATV::cpu::semiempirical::internal
{
inline bool beyond_gamma(const std::vector<cpu::electronic::KPoint>& points)
{
    return points.size() != 1 || std::ranges::any_of(points.front().frac, [](double x) { return x != 0.; });
}
} // namespace ATV::cpu::semiempirical::internal
