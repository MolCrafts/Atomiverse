#pragma once

#include <cmath>
#include <cstdint>
#include <numbers>

#include "atomiverse/cpu/frame/frame.h"

namespace atv_perf::electrolyte
{
inline constexpr int n = 50000;
inline constexpr double alpha = .3;
inline const double length = std::cbrt(n / .04);
inline const double radius = std::numbers::pi * 36 / (alpha * length);
inline const double accuracy = std::exp(-1.00001 * radius * radius);

/// Disordered monovalent ions at a density of 0.04 per cubic angstrom.
inline void populate(ATV::cpu::Frame& frame)
{
    using namespace ATV;
    constexpr int side = 37;
    frame.box = cpu::Box::orthorhombic(length, length, length);
    std::uint32_t state = 12345;
    for (int i = 0; i < n; ++i)
    {
        int slot = i * 7919 % (side * side * side);
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            state = 1664525U * state + 1013904223U;
            frame.span(key)[i] = (slot % side + .2 + .6 * state / 4294967296.) * (length / side);
            slot /= side;
        }
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_charge)[i] = 1 - 2 * (i % 2);
    }
}
} // namespace atv_perf::electrolyte
