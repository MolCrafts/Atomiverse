#pragma once

#include <array>
#include <vector>

#include "atomiverse/core/planewave/internal/d3.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::pw::internal {
using ATV::pw::D3Damping;

struct PeriodicD3 {
    using Coefficient = ATV::pw::internal::d3::Coefficient;
    static constexpr auto interpolate = ATV::pw::internal::d3::interpolate;
    static constexpr auto pair = ATV::pw::internal::d3::pair;
    static constexpr auto triangle = ATV::pw::internal::d3::triangle;

    PeriodicD3(const Frame& frame, D3Damping damping, bool three_body);
    double energy_ha = 0;
    std::vector<std::array<double, 3>> forces_ha_bohr;
    std::array<double, 6> virial_ha{};
};
} // namespace ATV::cpu::pw::internal
