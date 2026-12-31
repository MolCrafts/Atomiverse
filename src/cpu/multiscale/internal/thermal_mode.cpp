/// @file cpu/multiscale/internal/thermal_mode.cpp
#include "atomiverse/cpu/multiscale/internal/thermal_mode.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace ATV::cpu::multiscale::internal
{
namespace
{

struct Axis
{
    std::array<long double, 3> direction{};
    std::vector<long double> position, velocity;
    long double squared_length = 0;
};

long double dot(std::span<const long double> a, std::span<const long double> b)
{
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.L);
}

void center(std::span<long double> values)
{
    const auto mean = std::accumulate(values.begin(), values.end(), 0.L) / values.size();
    for (auto& value : values)
        value -= mean;
}

// Restore the small projected coordinates before another orthogonalization.
// On a very slender, obliquely oriented patch the original Jacobi rotations
// can lose their low bits to cancellation against the long axis.
long double compensated_projection(const Vec3& point, const Vec3& origin, const std::array<long double, 3>& direction)
{
    long double sum = 0;
    long double error = 0;
    for (int j = 0; j < 3; ++j)
    {
        const long double x = point[j];
        const long double y = origin[j];
        const long double offset = x - y;
        const auto tail = std::abs(x) >= std::abs(y) ? (x - offset) - y : (-y - offset) + x;
        const auto value = offset * direction[j];
        const auto next = sum + value;
        error += std::fma(offset, direction[j], -value) + tail * direction[j];
        error += std::abs(sum) >= std::abs(value) ? (sum - next) + value : (value - next) + sum;
        sum = next;
    }
    return sum + error;
}

// One-sided Jacobi SVD of the centered positions. Carry the velocities and
// unit axes through the same rotations, retaining a possible zero normal column.
void principal_axes(std::array<Axis, 3>& axes)
{
    constexpr auto tolerance = 8 * std::numeric_limits<long double>::epsilon();
    for (int sweep = 0; sweep < 64; ++sweep)
    {
        bool changed = false;
        for (int i = 0; i < 3; ++i)
        {
            auto& a = axes[i];
            for (int j = i + 1; j < 3; ++j)
            {
                auto& b = axes[j];
                const auto aa = dot(a.position, a.position);
                const auto bb = dot(b.position, b.position);
                const auto ab = dot(a.position, b.position);
                // A vanishing column can stay parallel to another through
                // roundoff even when the next rotation is below epsilon squared.
                if (std::abs(ab) <= tolerance * (std::sqrt(aa) * std::sqrt(bb) + tolerance * std::max(aa, bb)))
                    continue;
                const auto delta = (bb - aa) / 2;
                const auto t = ab / (delta + std::copysign(std::hypot(delta, ab), delta));
                const auto c = 1 / std::hypot(1.L, t);
                const auto s = c * t;
                const auto rotate = [&](std::span<long double> x, std::span<long double> y) {
                    for (std::size_t k = 0; k < x.size(); ++k)
                    {
                        const auto u = x[k];
                        const auto v = y[k];
                        x[k] = c * u - s * v;
                        y[k] = s * u + c * v;
                    }
                };
                rotate(a.position, b.position);
                rotate(a.velocity, b.velocity);
                rotate(a.direction, b.direction);
                changed = true;
            }
        }
        if (!changed)
        {
            for (auto& axis : axes)
            {
                center(axis.position);
                axis.squared_length = dot(axis.position, axis.position);
            }
            std::ranges::sort(axes, [](const Axis& a, const Axis& b) { return a.squared_length > b.squared_length; });
            return;
        }
    }
    throw std::invalid_argument("thermal_mode: unresolved principal axes");
}

} // namespace

std::vector<Vec3> thermal_mode(std::span<const Vec3> positions, std::span<const Vec3> velocities)
{
    const auto n = positions.size();
    if (n < 4 || n != velocities.size())
        throw std::invalid_argument("thermal_mode: expected matching positions and velocities of at least four atoms");

    std::array<Axis, 3> axes;
    long double extent = 0;
    long double speed = 0;
    for (int j = 0; j < 3; ++j)
    {
        auto& a = axes[j];
        a.direction[j] = 1;
        a.position.resize(n);
        a.velocity.resize(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!std::isfinite(positions[i][j]) || !std::isfinite(velocities[i][j]))
                throw std::invalid_argument("thermal_mode: nonfinite position or velocity");
            a.position[i] = static_cast<long double>(positions[i][j]) - positions[0][j];
            a.velocity[i] = velocities[i][j];
            extent = std::max(extent, std::abs(a.position[i]));
            speed = std::max(speed, std::abs(a.velocity[i]));
        }
    }
    if (!(extent > 0 && std::isfinite(extent) && speed > 0))
        throw std::invalid_argument("thermal_mode: unresolved patch extent or zero velocity");

    long double original = 0;
    for (auto& a : axes)
    {
        for (auto& p : a.position)
            p /= extent;
        center(a.position);
        for (auto& v : a.velocity)
            v /= speed;
        original += dot(a.velocity, a.velocity);
    }
    principal_axes(axes);
    // Refine when forming the shorter tangent can lose five or more digits.
    if (axes[1].squared_length < 1e-10L * axes[0].squared_length)
    {
        for (auto& a : axes)
        {
            for (std::size_t i = 0; i < n; ++i)
                a.position[i] = compensated_projection(positions[i], positions[0], a.direction) / extent;
            center(a.position);
        }
        principal_axes(axes);
    }
    auto& [x, y, z] = axes;
    const auto largest = std::sqrt(x.squared_length);
    const auto second = std::sqrt(y.squared_length);
    // A small relative singular gap amplifies roundoff in the fitted normal.
    // Limit second-to-normal gap amplification to 1000, independently of the
    // aspect ratio of the in-plane patch.
    const auto gap = second - std::sqrt(z.squared_length);
    if (!(gap > std::max(1e-10L * largest, 1e-3L * second)))
        throw std::invalid_argument("thermal_mode: patch is collinear or has no distinct normal");

    // In these axes X,Y,Z are orthogonal position columns. The sum and
    // difference of normal rotation and shear, divided by sqrt(2), give
    // sqrt(2) X e_y and sqrt(2) Y e_x (up to signs). Along with X e_x,
    // Y e_y and the two tilts Z e_j - P_j e_z, these are orthogonal.
    // The extreme singular values of the six fields are sqrt(2)|X| and |Y|.
    const auto condition = std::numbers::sqrt2_v<long double> * largest / second;
    if (!(condition < 1e10L))
        throw std::invalid_argument("thermal_mode: ill-conditioned rotation and strain fields");
    for (int pass = 0; pass < 2; ++pass)
    {
        for (auto& a : axes)
            center(a.velocity);
        for (auto* const tangent : {&x, &y})
        {
            auto& u = tangent->velocity;
            const auto& p = tangent->position;
            const auto a = dot(x.position, u) / x.squared_length;
            const auto b = dot(y.position, u) / y.squared_length;
            const auto tilt = (dot(z.position, u) - dot(p, z.velocity)) / (z.squared_length + tangent->squared_length);
            for (std::size_t i = 0; i < n; ++i)
            {
                u[i] -= a * x.position[i] + b * y.position[i] + tilt * z.position[i];
                z.velocity[i] += tilt * p[i];
            }
        }
    }

    std::vector<Vec3> residual(n);
    long double remaining = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            long double value = 0;
            for (const auto& axis : axes)
                value += axis.velocity[i] * axis.direction[j];
            if (!(std::abs(value * speed) <= std::numeric_limits<double>::max()))
                throw std::invalid_argument("thermal_mode: unrepresentable residual");
            residual[i][j] = static_cast<double>(value * speed);
            const auto returned = residual[i][j] / speed;
            remaining += returned * returned;
        }
    }
    const auto noise = 64 * std::numeric_limits<double>::epsilon() * condition * std::sqrt(original);
    if (!(std::sqrt(remaining) > noise))
        throw std::invalid_argument("thermal_mode: no resolved thermal velocity");
    return residual;
}

} // namespace ATV::cpu::multiscale::internal
