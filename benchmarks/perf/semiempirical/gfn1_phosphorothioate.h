#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_perf
{
// MeO–[P(=S)(OMe)–O]n–Me, coordinates in Å. A half turn about x
// and a translation of 2.24 Å continue the nonplanar P–O backbone.
inline ATV::cpu::Frame phosphorothioate(int repeats)
{
    using namespace ATV;
    struct Site
    {
        int number;
        double x, y, z;
    };
    constexpr Site left[] = {{6, -2.49745538, 0.32756226, -0.39945168},
                             {1, -2.57142192, 1.25502735, 0.16838409},
                             {1, -2.98544637, -0.47603728, 0.15208488},
                             {1, -2.98544637, 0.45337703, -1.3659585},
                             {8, -1.12, 0, -0.6}};
    constexpr Site repeat[] = {{15, 0, 0.98, 0},
                               {16, -0.73288763, 2.144, 1.36805691},
                               {8, 0.60066564, 1.934, -1.12124252},
                               {6, 0.50453252, 3.34943515, -0.94179404},
                               {1, -0.00023413, 3.56276879, 0.00043704},
                               {1, -0.06422297, 3.78221739, -1.76478658},
                               {1, 1.50477836, 3.78221739, -0.92425015},
                               {8, 1.12, 0, 0.6}};
    constexpr Site right[] = {{6, 2.49745538, 0.32756226, 0.39945168},
                              {1, 2.57142192, 1.25502735, -0.16838409},
                              {1, 2.98544637, -0.47603728, -0.15208488},
                              {1, 2.98544637, 0.45337703, 1.3659585}};
    cpu::Frame frame(8 * repeats + 9);
    frame.box = cpu::Box::cubic(4.48 * repeats + 40.);
    int i = 0;
    auto append = [&](const auto& sites, int j) {
        const double sign = j % 2 ? -1. : 1.;
        for (const auto& site : sites)
        {
            frame.span(kAtom_atomic_number)[i] = site.number;
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_mass)[i] = 1;
            frame.span(kAtom_x)[i] = site.x + 2.24 * j;
            frame.span(kAtom_y)[i] = sign * site.y;
            frame.span(kAtom_z)[i] = sign * site.z;
            ++i;
        }
    };
    append(left, 0);
    for (int j = 0; j < repeats; ++j)
        append(repeat, j);
    append(right, repeats - 1);
    return frame;
}
} // namespace atv_perf
