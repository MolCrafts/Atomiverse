#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

#include <cmath>

namespace atv_perf
{
// Planar all-trans C(2p)H(2p+2), p double bonds, lengths in angstrom.
// For H-(CH=N)p-H replace alternate CH groups by N and use imine bond lengths.
inline void polyene(ATV::cpu::Frame& frame, int pairs, bool imine = false)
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
        const bool nitrogen = imine && i % 2 != 0;
        atom(nitrogen ? 7 : 6, x, y);
        if (!nitrogen)
            atom(1, x, y - sign * 1.09);
        if (i == 0 || i == 2 * pairs - 1)
        {
            const double bond = nitrogen ? 1.01 : 1.09;
            atom(1, x - sign * cos30 * bond, y + sign * 0.5 * bond);
        }
        const double r = imine ? (i % 2 == 0 ? 1.28 : 1.43) : (i % 2 == 0 ? 1.34 : 1.46);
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
