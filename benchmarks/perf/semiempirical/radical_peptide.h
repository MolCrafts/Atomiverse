#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_perf
{
// Neutral [NH-CH2-CO]n-H in angstrom, with a radical on the terminal nitrogen.
inline void place_radical_peptide(ATV::cpu::Frame& frame, int n)
{
    using namespace ATV;
    int atom = 0;
    auto place = [&](int z, double x, double y, double height = 0.) {
        frame.span(kAtom_atomic_number)[atom] = z;
        frame.span(kAtom_tag)[atom] = atom + 1;
        frame.span(kAtom_x)[atom] = x;
        frame.span(kAtom_y)[atom] = y;
        frame.span(kAtom_z)[atom] = height;
        ++atom;
    };
    for (int i = 0; i < n; ++i)
    {
        const double x = 3.75 * i;
        const double y = .635 * (i % 2);
        const int sign = 1 - 2 * (i % 2);
        place(7, x, y);
        place(1, x, y - sign * 1.01);
        place(6, x + 1.26, y + sign * .73);
        place(1, x + 1.26, y + sign * 1.36, .89);
        place(1, x + 1.26, y + sign * 1.36, -.89);
        place(6, x + 2.59, y - sign * .035);
        place(8, x + 2.59, y - sign * 1.265);
        if (i + 1 == n)
            place(1, x + 3.54, y + sign * .515);
    }
}
} // namespace atv_perf
