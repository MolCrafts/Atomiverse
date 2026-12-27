#pragma once
#include "atomiverse/core/csvr.h"
#include <cmath>
#include <gtest/gtest.h>

namespace atv_test {
struct CsvrCase {
    double kinetic, temperature, dof;
    ATV::md::CsvrNoise noise;

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        double alpha2() const {
        return ATV::md::csvr_alpha2(kinetic, dof * temperature / 2, dof, 0.002,
                                    0.01, noise);
    }

    void check(double a2) const {
        const double c = std::exp(-0.2);
        const double q = (1 - c) * temperature / 2;
        const double projection =
            std::sqrt(c * kinetic) + std::sqrt(q) * noise.r1;
        const double next = projection * projection + q * noise.sum_sq;
        auto near = [](double value, double expected) {
            EXPECT_NEAR(value, expected, 1e-9 * std::abs(expected));
        };
        near(a2, next / kinetic);
        near(kinetic * a2, next);
        near(std::sqrt(a2), std::sqrt(next / kinetic));
        near(kinetic * (1 - a2), kinetic - next);
    }
};
inline constexpr CsvrCase csvr_cases[] = {{2, 0.8, 3, {-1.2, 0}},
                                          {12, 1, 21, {0.4, 17}},
                                          {24, 2, 45, {-0.7, 41}},
                                          {1, 3, 1, {1.5, 0}}};
} // namespace atv_test
