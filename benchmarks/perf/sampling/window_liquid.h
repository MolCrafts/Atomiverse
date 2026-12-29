#pragma once

#include <cmath>
#include <cstdint>

#include "atomiverse/cpu/frame/frame.h"

namespace atv_perf::window_liquid
{
using namespace ATV;
inline constexpr int side = 37;
inline constexpr int n = side * side * side;
inline constexpr double spacing = 120.0 / side;

/// @brief Fill the shared periodic liquid snapshot for alchemical window measurements.
inline void fill(cpu::Frame& frame, int id)
{
    frame.box = cpu::Box::cubic(side * spacing);
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_mass)[i] = 12;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_charge)[i] = i == n - 1 ? 0 : (i % 2 ? .5 : -.5);
        // Reproducible jitter on a 1/2048 nm grid, exact in single precision.
        auto coordinate = [&](int axis, int cell) {
            auto h = static_cast<std::uint32_t>(i + 1 + n * (3 * id + axis)) * 2654435761U;
            h = (h ^ (h >> 16)) * 2246822519U;
            const double x = spacing * (cell + .5) + .15 * (h / 2147483648. - 1);
            return std::round(x * 204.8) / 204.8;
        };
        frame.span(kAtom_x)[i] = coordinate(0, i % side);
        frame.span(kAtom_y)[i] = coordinate(1, i / side % side);
        frame.span(kAtom_z)[i] = coordinate(2, i / side / side);
    }
}
} // namespace atv_perf::window_liquid
