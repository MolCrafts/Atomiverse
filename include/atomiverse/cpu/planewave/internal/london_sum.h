#pragma once

#include "atomiverse/core/mat3.h"
#include "atomiverse/electronic/london_d2.h"
#include <array>
#include <span>

namespace ATV::cpu::pw::internal {

struct LondonSum {
    double energy_ha = 0;
    std::vector<std::array<double, 3>> forces_au;
    std::array<double, 6> virial_ha{};

    LondonSum(const electronic::LondonD2& model, const Mat3& cell_bohr,
              std::span<const Vec3> positions_bohr,
              std::span<const std::size_t> species);
};

} // namespace ATV::cpu::pw::internal
