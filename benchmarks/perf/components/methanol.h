#pragma once

#include "../core/perf.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_perf
{
/// @brief Periodic methanol lattice at liquid density, six atoms per site.
inline ATV::cpu::Frame methanol(int side)
{
    using namespace ATV;
    if (side < 3 || side > 700)
        throw UsageError("choose a lattice side in [3,700]");
    const int n = 6 * side * side * side;
    constexpr double spacing = 4.07;
    constexpr double offset[][3] = {{-.77, .013, .031},  {.65, -.025, .01},    {.98, .90, .086},
                                    {-1.13, 1.03, .043}, {-1.13, -.515, .892}, {-1.13, -.51, -.892}};
    constexpr int species[] = {6, 8, 1, 1, 1, 1};
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(side * spacing);
    for (int i = 0; i < n; ++i)
    {
        const int m = i / 6;
        const int layer = m / side / side;
        const int k = i % 6;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = species[k];
        f.span(kAtom_type)[i] = k == 0 ? 0 : k == 1 ? 2 : 1;
        f.span(kAtom_mass)[i] = k == 0 ? 12 : k == 1 ? 15.999 : 1.008;
        f.span(kAtom_x)[i] = spacing * (m % side + .5) + offset[k][0];
        f.span(kAtom_y)[i] = spacing * (m / side % side + .5) + offset[k][1];
        f.span(kAtom_z)[i] = spacing * (layer + .5) + offset[k][2];
    }
    return f;
}
} // namespace atv_perf
