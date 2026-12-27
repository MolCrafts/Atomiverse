#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::path::internal {
inline void muller_brown_force(cpu::Frame& f) {
    if (f.nlocal() != 1)
        throw std::invalid_argument("Müller–Brown requires one particle");
    constexpr double kA[4] = {-200.0, -100.0, -170.0, 15.0};
    constexpr double kAa[4] = {-1.0, -1.0, -6.5, 0.7};
    constexpr double kBb[4] = {0.0, 0.0, 11.0, 0.6};
    constexpr double kCc[4] = {-10.0, -10.0, -6.5, 0.7};
    constexpr double kX0[4] = {1.0, 0.0, -0.5, -1.0};
    constexpr double kY0[4] = {0.0, 0.5, 1.5, 1.0};
    const double x = f.span(kAtom_x)[0];
    const double y = f.span(kAtom_y)[0];
    double v = 0, dvdx = 0, dvdy = 0;
    for (int k = 0; k < 4; ++k) {
        const double dx = x - kX0[k];
        const double dy = y - kY0[k];
        const double e =
            kA[k]
            * std::exp(kAa[k] * dx * dx + kBb[k] * dx * dy + kCc[k] * dy * dy);
        v += e;
        dvdx += e * (2.0 * kAa[k] * dx + kBb[k] * dy);
        dvdy += e * (kBb[k] * dx + 2.0 * kCc[k] * dy);
    }
    f.meta.get(kEnergy) = v;
    f.span(kAtom_fx)[0] = -dvdx;
    f.span(kAtom_fy)[0] = -dvdy;
    f.span(kAtom_fz)[0] = 0;
}

} // namespace ATV::cpu::path::internal
