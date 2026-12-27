#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ATV::md::internal {
inline std::array<bool, 3> spring_axes(double K, const std::string& direction) {
    if (!std::isfinite(K) || K <= 0)
        throw std::invalid_argument(
            "FixSpringSelf: K must be finite and positive");
    if (direction != "xyz" && direction != "xy" && direction != "xz"
        && direction != "yz" && direction != "x" && direction != "y"
        && direction != "z")
        throw std::invalid_argument(
            "FixSpringSelf: use xyz, xy, xz, yz, x, y or z");
    return {direction.find('x') != std::string::npos,
            direction.find('y') != std::string::npos,
            direction.find('z') != std::string::npos};
}
} // namespace ATV::md::internal
