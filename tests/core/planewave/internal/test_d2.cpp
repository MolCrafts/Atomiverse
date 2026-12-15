/// @file tests/core/planewave/internal/test_d2.cpp
/// @brief Unit tests of the periodic D2 pair kernel (core/planewave/
///        internal/d2.h): the energy expression of QE `energy_london`, its
///        r² derivative against a central difference, and QE's saturated
///        damping. Suite `D2` (free functions of the file).
#include <gtest/gtest.h>

#include <cmath>

#include "atomiverse/core/planewave/internal/d2.h"

namespace d2 = ATV::pw::internal::d2;

TEST(D2, PairMatchesDampedDispersionEnergy) {
    const d2::D2Pair pair{12.0, 5.2};
    const double r = 4.1;
    const double damping =
        1 / (1 + std::exp(-d2::kSteepness * (r / pair.radius - 1)));
    EXPECT_NEAR(d2::pair(pair, r * r).energy,
                -pair.c6 * damping / std::pow(r, 6), 1e-15);
}

TEST(D2, PairDerivativeMatchesFiniteDifference) {
    const d2::D2Pair pair{12.0, 5.2};
    constexpr double step = 1e-5;
    for (double squared : {9.0, 27.0, 60.0}) { // across the damping edge
        const double upper = d2::pair(pair, squared + step).energy;
        const double lower = d2::pair(pair, squared - step).energy;
        EXPECT_NEAR(d2::pair(pair, squared).derivative,
                    (upper - lower) / (2 * step), 1e-10)
            << squared;
    }
}

TEST(D2, PairSaturatesDampingBeyondQeSwitch) {
    const d2::D2Pair pair{3.0, 2.0};
    // β (r/R − 1) ≥ 40 ⇔ r ≥ 3R: f = 1 exactly, as in QE.
    const double r = 3 * pair.radius;
    const auto term = d2::pair(pair, r * r);
    EXPECT_DOUBLE_EQ(term.energy, -pair.c6 / std::pow(r, 6));
    EXPECT_DOUBLE_EQ(term.derivative, 3 * pair.c6 / std::pow(r, 8));
}
