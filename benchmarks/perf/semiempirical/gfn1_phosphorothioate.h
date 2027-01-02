#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_perf
{
// MeO–[P(=S)(OMe)–O]n–Me, coordinates in Å. A half turn about x
// and a translation of 2.24 Å continue the nonplanar P–O backbone.
// Full molecular neighbor lists, 12 repeats (105 atoms), one AMD EPYC 9965
// thread at 300 K. Median of three alternating warm Python calc_forces
// and singlepoint calls, including charges and gradients, 250 iterations max.
// GFN1 (2e-9 e, accuracy 0.0001) took 0.548 s vs xtb 6.8.0 at 0.674 s
// and 0.553 s vs tblite 0.8.0 at 1.075 s. IPEA (2e-7 e, accuracy 0.01)
// took 0.570 s vs xtb 6.8.0 with param_ipea-xtb.txt at 0.754 s and
// 0.572 s vs tblite 0.8.0 IPEA1-xTB at 1.073 s. All pairs agreed within
// 1e-4 eV, 1e-4 e and 1e-3 eV/Angstrom per signed force component.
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
