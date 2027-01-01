#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

#include <cmath>

namespace atv_perf
{
// Planar all-trans C(2p)H(2p+2), p double bonds, lengths in angstrom.
inline void polyene(ATV::cpu::Frame& frame, int pairs)
{
    using namespace ATV;
    int row = 0;
    auto atom = [&](int z, double x, double y) {
        frame.span(kAtom_atomic_number)[row] = z;
        frame.span(kAtom_tag)[row] = row + 1;
        frame.span(kAtom_x)[row] = x;
        frame.span(kAtom_y)[row] = y;
        frame.span(kAtom_z)[row] = 0;
        ++row;
    };
    const double cos30 = std::sqrt(0.75);
    double x = 0;
    double y = 0;
    for (int i = 0; i < 2 * pairs; ++i)
    {
        const double sign = i % 2 == 0 ? 1. : -1.;
        atom(6, x, y);
        atom(1, x, y - sign * 1.09);
        if (i == 0 || i == 2 * pairs - 1)
            atom(1, x - sign * cos30 * 1.09, y + sign * 0.545);
        const double r = i % 2 == 0 ? 1.34 : 1.46;
        x += cos30 * r;
        y += sign * 0.5 * r;
    }
}

inline void set_polyene(ATV::cpu::Frame& frame)
{
    using namespace ATV;
    const int pairs = (frame.nlocal() - 2) / 4;
    frame.box = cpu::Box::cubic(10. * pairs + 20.);
    polyene(frame, pairs);
}
} // namespace atv_perf
