#pragma once
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace ATV::cpu::internal
{
// Carbon radius in Å from the rolled graphene circumference.
// Zhigilei, Wei and Srivastava, Phys. Rev. B 71, 165417 (2005).
inline double nanotube_radius(int n, int m, const char* style)
{
    if (n < 0 || m < 0 || (n == 0 && m == 0))
        throw std::invalid_argument(std::string(style) + ": n and m must be nonnegative and not both zero");
    const double a = n;
    const double b = m;
    return 1.421 * std::sqrt(3 * (a * a + a * b + b * b)) / (2 * std::numbers::pi);
}
} // namespace ATV::cpu::internal
