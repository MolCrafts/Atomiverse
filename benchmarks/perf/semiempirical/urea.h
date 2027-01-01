/// @file benchmarks/perf/semiempirical/urea.h
/// @brief Finite cluster cut from tetragonal urea.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include <cmath>

namespace atv_perf
{
inline void place_urea(ATV::cpu::Frame& frame)
{
    using namespace ATV;
    constexpr int species[] = {6, 8, 7, 7, 1, 1, 1, 1};
    constexpr double motif[][3] = {{0, 0, .326},         {0, 0, .595},        {.145, .145, .175},
                                   {-.145, -.145, .175}, {.144, .144, -.039}, {-.144, -.144, -.039},
                                   {.257, .257, .282},   {-.257, -.257, .282}};
    const int molecules = frame.nlocal() / 8;
    const int n = static_cast<int>(std::ceil(std::cbrt(molecules / 2.)));
    frame.box = cpu::Box::cubic(6. * n + 40.);
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const int copy = a / 16;
        const int i = copy / (n * n);
        const auto& [x, y, z] = motif[a % 8];
        const bool second = a % 16 >= 8;
        const double u = i + (second ? .5 - y : x);
        const double v = copy / n % n + (second ? x : .5 + y);
        const double w = copy % n + (second ? -z : z);
        frame.span(kAtom_atomic_number)[a] = species[a % 8];
        frame.span(kAtom_tag)[a] = a + 1;
        frame.span(kAtom_x)[a] = 20. + 5.565 * u;
        frame.span(kAtom_y)[a] = 20. + 5.565 * v;
        frame.span(kAtom_z)[a] = 20. + 4.684 * w;
    }
}
} // namespace atv_perf
