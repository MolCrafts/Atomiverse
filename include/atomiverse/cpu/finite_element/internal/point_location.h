/// @file cpu/finite_element/internal/point_location.h
/// @brief Distinguish a point on an element from a nearby extrapolation.
#pragma once

#include "atomiverse/cpu/finite_element/element.h"

namespace ATV::cpu::fem::internal
{

struct PointLocation
{
    Vec3 at;
    bool precise{}; ///< On the element to roundoff, without relying on the edge tolerance.

    static std::optional<PointLocation> find(const Element& element, std::span<const Vec3> position, const Vec3& point);
};

} // namespace ATV::cpu::fem::internal
