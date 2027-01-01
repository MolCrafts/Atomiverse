/// @file benchmarks/perf/semiempirical/hydrated_acetate.h
/// @brief A finite water grid around acetate. Reverse alternate layers to limit the net dipole.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include <cmath>

namespace atv_perf
{
inline void hydrate_acetate(ATV::cpu::Frame& frame, bool alternate_layers)
{
    using namespace ATV;
    const int waters = (frame.nlocal() - 7) / 3;
    int side = static_cast<int>(std::cbrt(waters + 2));
    if (side * side * side < waters + 2)
        ++side;
    frame.box = cpu::Box::cubic(3.25 * side + 42.);
    int a = 0;
    auto atom = [&](int species, double x, double y, double z) {
        frame.span(kAtom_atomic_number)[a] = species;
        frame.span(kAtom_tag)[a] = a + 1;
        frame.span(kAtom_x)[a] = x;
        frame.span(kAtom_y)[a] = y;
        frame.span(kAtom_z)[a] = z;
        ++a;
    };
    atom(6, 0., 0., 0.);
    atom(6, 1.52, .02, .01);
    atom(8, 2.16, 1.08, -.04);
    atom(8, 2.13, -1.1, .07);
    atom(1, -.36, .98, .14);
    atom(1, -.39, -.62, .83);
    atom(1, -.33, -.39, -.96);
    // Acetate occupies two sites of the 3.25 Å oxygen grid.
    for (int p = 0; a < frame.nlocal(); ++p)
    {
        const int i = p / (side * side) - side / 2;
        const int j = p / side % side - side / 2;
        const int k = p % side - side / 2;
        if ((i == 0 || i == 1) && j == 0 && k == 0)
            continue;
        atom(8, 3.25 * i, 3.25 * j, 3.25 * k);
        const double sign = alternate_layers && k % 2 != 0 ? -1. : 1.;
        atom(1, 3.25 * i + sign * .96, 3.25 * j, 3.25 * k);
        atom(1, 3.25 * i - sign * .24, 3.25 * j + sign * .93, 3.25 * k + .1);
    }
}
} // namespace atv_perf
