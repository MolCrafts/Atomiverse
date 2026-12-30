#pragma once

#include <cmath>
#include <numbers>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_perf
{
// Linear acene with regular fused hexagons. The interior shared edges have no hydrogens.
inline ATV::cpu::Frame acene(int rings)
{
    using namespace ATV;
    cpu::Frame frame(6 * rings + 6);
    frame.box = cpu::Box::cubic(20.0 + 3.0 * rings);
    int index = 0;
    const auto atom = [&](int z, double x, double y) {
        frame.span(kAtom_atomic_number)[index] = z;
        frame.span(kAtom_mass)[index] = z == 6 ? 12.011 : 1.008;
        frame.span(kAtom_x)[index] = x;
        frame.span(kAtom_y)[index] = y;
        frame.span(kAtom_z)[index++] = 0.0;
    };
    constexpr double cc = 1.40;
    constexpr double ch = 1.08;
    const double dx = std::numbers::sqrt3 / 2;
    for (int side : {-1, 1})
    {
        for (int ring = 0; ring < rings; ++ring)
        {
            const double center = 2 * ring * cc * dx;
            atom(6, center, side * cc);
            atom(1, center, side * (cc + ch));
        }
        for (int edge = 0; edge <= rings; ++edge)
        {
            const double x = (2 * edge - 1) * cc * dx;
            atom(6, x, side * cc / 2);
            if (edge == 0 || edge == rings)
                atom(1, x + (edge == 0 ? -ch : ch) * dx, side * (cc + ch) / 2);
        }
    }
    return frame;
}
} // namespace atv_perf
