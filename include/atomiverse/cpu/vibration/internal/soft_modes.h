#pragma once

#include <cmath>

#include "atomiverse/cpu/vibration/nist_constants.h"

namespace ATV::cpu::vib::internal {
#ifdef __CUDACC__
#define ATV_MODE_HD __host__ __device__
#else
#define ATV_MODE_HD
#endif

// TwoSum and the FMA product residual retain the curvature left after
// cancellation of stiff Cartesian terms, including in a parallel reduction.
struct Curvature {
    double hi, lo, norm;

    ATV_MODE_HD Curvature operator+(Curvature b) const {
        double sum = hi + b.hi;
        double z = sum - hi;
        double error = (hi - (sum - z)) + (b.hi - z);
        return {sum, (lo + b.lo) + error, norm + b.norm};
    }
    ATV_MODE_HD Curvature scaled(double x) const {
        double product = hi * x;
        return {product, std::fma(hi, x, -product) + lo * x, norm};
    }
    ATV_MODE_HD double value() const {
        return (hi + lo) / norm * nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2;
    }
};

// One disjoint Jacobi sweep. Pair mutual nearest neighbours only, breaking
// ties toward the left, so no column participates in two rotations.
ATV_MODE_HD inline bool soft_pair(const double* values, int m, int i,
                                  double soft) {
    if (i + 1 >= m || std::abs(values[i]) >= soft
        || std::abs(values[i + 1]) >= soft)
        return false;
    double gap = values[i + 1] - values[i];
    return (i == 0 || gap < values[i] - values[i - 1])
           && (i + 2 == m || gap <= values[i + 2] - values[i + 1]);
}

struct SoftRotation {
    double c, s, first, second;

    ATV_MODE_HD SoftRotation(Curvature a, Curvature b, Curvature d) {
        double off = (b.hi + b.lo) / std::sqrt(a.norm * d.norm)
                     * nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2;
        double half = (d.value() - a.value()) * 0.5;
        double t =
            off == 0
                ? 0
                : off / (half + std::copysign(std::hypot(half, off), half));
        c = 1 / std::sqrt(1 + t * t);
        s = t * c;
        first = a.value() - t * off;
        second = d.value() + t * off;
    }
};
#undef ATV_MODE_HD
} // namespace ATV::cpu::vib::internal
