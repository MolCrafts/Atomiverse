/// @file benchmarks/perf/semiempirical/formamide_cluster.h
/// @brief Polar formamide cluster repeated n times along each axis.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_perf
{
inline void formamide_cluster(ATV::cpu::Frame& frame, int n)
{
    using namespace ATV;
    frame.box = cpu::Box::cubic(20. + 6. * n);
    constexpr int z[] = {6, 8, 7, 1, 1, 1};
    constexpr double xyz[][3] = {{0., 0., 0.},      {1.22, .03, -.02},   {-.67, 1.17, .04},
                                 {-.54, -.96, .05}, {-1.68, 1.16, -.05}, {-.18, 2.05, .10}};
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const int copy = a / 6;
        const int i = copy / (n * n);
        const int j = copy / n % n;
        const int k = copy % n;
        const int orientation = k % 2 == 0 ? 1 : -1;
        frame.span(kAtom_atomic_number)[a] = z[a % 6];
        frame.span(kAtom_tag)[a] = a + 1;
        frame.span(kAtom_x)[a] = orientation * xyz[a % 6][0] + 5.1 * i;
        frame.span(kAtom_y)[a] = orientation * xyz[a % 6][1] + 5.25 * j;
        frame.span(kAtom_z)[a] = xyz[a % 6][2] + 3.65 * k;
    }
}
} // namespace atv_perf
