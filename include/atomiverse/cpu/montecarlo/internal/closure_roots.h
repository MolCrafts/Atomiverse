#pragma once

#include <array>
#include <span>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::mc::internal
{

/// P3..P5 at fixed P2. A singular or unresolved set is never sampled.
struct ClosureRoots
{
    std::array<std::array<Vec3, 3>, 16> points{};
    int count = 0;
    bool resolved = false;
};

ClosureRoots closure_roots(std::span<const Vec3> original, const Vec3& driven);

} // namespace ATV::cpu::mc::internal
