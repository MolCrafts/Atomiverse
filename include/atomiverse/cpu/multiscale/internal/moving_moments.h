/// @file cpu/multiscale/internal/moving_moments.h
/// @brief Time integrals on one moving triangle or bilinear quadrilateral.
#pragma once

#include <array>
#include <span>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Integrals of H, s H and s² H in face order. A triangle leaves the fourth slot zero.
/// The endpoint rows are populated only at the start and end of the full step.
struct MovingMoments
{
    std::array<long double, 4> m0{}, m1{}, m2{}, begin{}, end{};
    std::array<long double, 4> quadratic{}; // s² coefficient of each polynomial weight.
    bool polynomial = false;                // Full-step row with at most quadratic time dependence.
    long double gap = 0;                    // Integral of point height minus projected height [length].
};

/// @brief Integrate a full step with linearly interpolated face coordinates.
/// @param begin Initial barycentric or bilinear shape weights in cyclic face order.
/// @param end Final shape weights in the same order.
/// @return Endpoint weights, quadratic coefficients and time moments, with zero gap.
/// @throws std::invalid_argument For inconsistent sizes or invalid shape weights.
[[nodiscard]] MovingMoments polynomial_moments(std::span<const long double> begin, std::span<const long double> end);

/// @brief Integrate a segment already located on a convex face by vertical projection.
/// @param nodes0 Cyclic vertex positions at the start of the full step [length].
/// @param nodes1 Matching vertex positions at the end of the full step [length].
/// @param point0 Initial point position [length].
/// @param point1 Final point position [length].
/// @param s0 Segment start in normalized step time.
/// @param s1 Segment end in normalized step time.
/// @return Shape moments and signed gap integrated from s0 to s1 without rescaling time.
/// @throws std::invalid_argument For invalid spans, times or unresolved projection or quadrature.
[[nodiscard]] MovingMoments moving_moments(std::span<const Vec3> nodes0, std::span<const Vec3> nodes1,
                                           const Vec3& point0, const Vec3& point1, double s0, double s1);

} // namespace ATV::cpu::multiscale::internal
