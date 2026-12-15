#pragma once

#include <array>
#include <vector>

#include "atomiverse/core/planewave/internal/d3.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::pw::internal {
using ATV::pw::D3Damping;

struct D3Geometry {
    explicit D3Geometry(const Frame& frame);
    std::vector<Vec3> positions, shifts;
    std::array<int, 3> pair_extent, coordination_extent;
    int capacity = 1;
};

struct PeriodicD3 {
    PeriodicD3(const Frame& frame, D3Damping damping, bool three_body);
    double energy_ha = 0;
    std::vector<std::array<double, 3>> forces_ha_bohr;
    std::array<double, 6> virial_ha{};
};
} // namespace ATV::cpu::pw::internal
