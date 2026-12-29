#pragma once
#include "atomiverse/core/vec3.h"
#include <array>

namespace ATV::cpu::mc::internal
{
/// Coordinates relative to L on a single unwrapped branch.
struct Bridge
{
    Vec3 h, p, q, r, t;
    [[nodiscard]] double determinant() const;
};

struct BridgeRoots
{
    std::array<Bridge, 4> roots;
    int count = 0;
};

/// Hold LP, HP, PR, LQ, PQ and RQ fixed while changing the exit anchors.
[[nodiscard]] BridgeRoots bridge_closure(const Bridge& source, const Vec3& r, const Vec3& t);
} // namespace ATV::cpu::mc::internal
