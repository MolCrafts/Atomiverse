#pragma once

#include <array>
#include <vector>

#include "atomiverse/core/planewave/dispersion.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::pw::internal {
using ATV::pw::D3Damping;

struct PeriodicD3 {
    struct Coefficient {
        double value, first, second;
    };
    struct Term {
        double energy;
        std::array<double, 3> derivative;
    };
    static Coefficient interpolate(int left, int right, double cn_left,
                                   double cn_right);
    static Term pair(D3Damping damping, double squared, double radius,
                     double ratio);
    static Term triangle(double first, double second, double third,
                         double radius_product);

    PeriodicD3(const Frame& frame, D3Damping damping, bool three_body);
    double energy_ha = 0;
    std::vector<std::array<double, 3>> forces_ha_bohr;
    std::array<double, 6> virial_ha{};
};
} // namespace ATV::cpu::pw::internal
