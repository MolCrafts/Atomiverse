#pragma once

#include <cmath>

namespace ATV::path::internal {

#ifdef __CUDACC__
#define ATV_STRING_HD __host__ __device__
#else
#define ATV_STRING_HD
#endif

struct StringSample {
    double energy, fx, fy, fz;
};

ATV_STRING_HD inline StringSample double_well(double x, double y, double z) {
    const double d = x * x - 1;
    return {d * d + 0.5 * (y * y + z * z), -4 * x * d, -y, -z};
}

ATV_STRING_HD inline StringSample muller_brown(double x, double y) {
    constexpr double kA[4] = {-200.0, -100.0, -170.0, 15.0};
    constexpr double kAa[4] = {-1.0, -1.0, -6.5, 0.7};
    constexpr double kBb[4] = {0.0, 0.0, 11.0, 0.6};
    constexpr double kCc[4] = {-10.0, -10.0, -6.5, 0.7};
    constexpr double kX0[4] = {1.0, 0.0, -0.5, -1.0};
    constexpr double kY0[4] = {0.0, 0.5, 1.5, 1.0};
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
    return {v, -dvdx, -dvdy, 0};
}

#undef ATV_STRING_HD
} // namespace ATV::path::internal
