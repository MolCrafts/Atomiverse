#pragma once
#include "atomiverse/cpu/frame/frame.h"
#include <cmath>

namespace atv_perf
{
// Slightly rotate and translate each water to break the supercell symmetry.
inline void water_crystal(ATV::cpu::Frame& frame, int n)
{
    using namespace ATV;
    Mat3 h;
    h(0, 0) = 5.31;
    h(0, 1) = 0.83;
    h(0, 2) = -0.47;
    h(1, 0) = h(2, 0) = h(2, 1) = 0;
    h(1, 1) = 5.68;
    h(1, 2) = 0.64;
    h(2, 2) = 6.11;
    frame.box = cpu::Box(h * n);
    constexpr double xyz[][3] = {{1.31, 1.57, 1.84}, {2.234, 1.729, 2.068}, {0.958, 2.412, 1.531},
                                 {3.72, 3.91, 4.24}, {4.518, 3.492, 4.589}, {3.859, 4.841, 4.041}};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int cell = i / 6;
        const int molecule = 1 + i / 3;
        const int layer = cell / n / n;
        const auto t =
            h * Vec3{static_cast<double>(layer), static_cast<double>(cell / n % n), static_cast<double>(cell % n)};
        const auto& r = xyz[i % 6];
        const auto& center = xyz[i % 6 - i % 3];
        const double angle = .06 * std::sin(1.3 * molecule);
        const double x = r[0] - center[0];
        const double y = r[1] - center[1];
        frame.span(kAtom_x)[i] =
            center[0] + x * std::cos(angle) - y * std::sin(angle) + t[0] + .05 * std::sin(.3 * molecule);
        frame.span(kAtom_y)[i] =
            center[1] + x * std::sin(angle) + y * std::cos(angle) + t[1] + .05 * std::sin(.7 * molecule);
        frame.span(kAtom_z)[i] = r[2] + t[2] + .05 * std::sin(1.1 * molecule);
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = i % 3 == 0 ? 8 : 1;
    }
}
} // namespace atv_perf
