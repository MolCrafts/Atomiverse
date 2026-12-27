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

ATV_STRING_HD inline StringSample double_well(const double* xs,
                                              const double* ys,
                                              const double* zs, int a, int n,
                                              double coupling) {
    const double x = xs[a], y = ys[a], z = zs[a];
    const double d = std::fma(x, x, -1.0);
    StringSample sample{d * d + 0.5 * (y * y + z * z), -4 * x * d, -y, -z};
    // Gather both spring forces locally and count each link at its left end.
    if (coupling > 0) {
        for (int j = a - 1; j <= a + 1; j += 2) {
            if (j < 0 || j >= n)
                continue;
            double dx = xs[j] - x, dy = ys[j] - y, dz = zs[j] - z;
            sample.fx = std::fma(coupling, dx, sample.fx);
            sample.fy = std::fma(coupling, dy, sample.fy);
            sample.fz = std::fma(coupling, dz, sample.fz);
            if (j > a)
                sample.energy += 0.5 * coupling * (dx * dx + dy * dy + dz * dz);
        }
    }
    return sample;
}

// Preserve small contributions through cancellation in the tangent dot
// product and through differences of adjacent arc coordinates.
struct CompensatedSum {
    double high, low;
    ATV_STRING_HD void operator+=(double value) {
        *this = *this + CompensatedSum{value, 0};
    }
    ATV_STRING_HD CompensatedSum operator+(CompensatedSum other) const {
        double s = high + other.high, b = s - high;
        double error =
            ((high - (s - b)) + (other.high - b)) + (low + other.low);
        double h = s + error;
        return {h, error - (h - s)};
    }
};

// The steep surface amplifies even a one-ulp difference between exp
// implementations over repeated redistribution. Reduce to |r| <= log(2)/2
// and evaluate exp(r) through degree 14 (remainder below 2e-19).
ATV_STRING_HD inline double surface_exp(double x) {
    if (!(x >= -745 && x <= 709))
        return std::exp(x);
    double k = std::nearbyint(x * 0x1.71547652b82fep+0);
    double r = std::fma(-k, 0x1.62e42fefa39efp-1, x);
    r = std::fma(-k, 0x1.abc9e3b39803fp-56, r);
    double p = 1;
    for (int i = 14; i > 0; --i)
        p = std::fma(r, p / i, 1.0);
    return std::ldexp(p, static_cast<int>(k));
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
        const double exponent =
            std::fma(kCc[k] * dy, dy,
                     std::fma(kBb[k] * dx, dy, std::fma(kAa[k] * dx, dx, 0.0)));
        const double e = std::fma(kA[k], surface_exp(exponent), 0.0);
        v += e;
        dvdx = std::fma(e, std::fma(2 * kAa[k], dx, kBb[k] * dy), dvdx);
        dvdy = std::fma(e, std::fma(2 * kCc[k], dy, kBb[k] * dx), dvdy);
    }
    return {v, -dvdx, -dvdy, 0};
}

#undef ATV_STRING_HD
} // namespace ATV::path::internal
