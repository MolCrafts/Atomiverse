/// @file tests/core/test_gto.cpp
/// @brief Unit tests of the free functions of core/gto.h: the scalar Boys
///        integral `boys_fn` and the sequence filler `boys_sequence`, against
///        the analytic pins of `core/gto_cases.h`.

#include <array>
#include <cmath>

#include <gtest/gtest.h>

#include "atomiverse/core/gto.h"

#include "core/gto_cases.h"

TEST(Gto, BoysFnMatchesAnalyticPinsAcrossSeriesAndRecurrenceBoundary) {
    for (const auto& c : gto_test::cases) {
        EXPECT_NEAR(ATV::boys_fn(c.order, c.argument), c.expected,
                    2e-14 * std::abs(c.expected) + 1e-300)
            << "order=" << c.order << " x=" << c.argument;
    }
}

TEST(Gto, BoysSequenceMatchesAnalyticPinsAtEveryMaxOrder) {
    // Check each pin in sequences ending at that order and at higher orders.
    // In particular F_0 must remain accurate when seeded from a higher order.
    for (const auto& c : gto_test::cases) {
        for (int extra : {0, 1, 6}) {
            std::array<double, 32> values{};
            ASSERT_LT(c.order + extra, values.size());
            ATV::boys_sequence(c.order + extra, c.argument, values.data());
            EXPECT_NEAR(values[c.order], c.expected,
                        2e-14 * std::abs(c.expected) + 1e-300)
                << "order=" << c.order << " x=" << c.argument
                << "max_order=" << c.order + extra;
        }
    }
}

TEST(Gto, BoysSequenceIsExactAtTinyNonzeroArgument) {
    std::array<double, 2> values{};
    ATV::boys_sequence(1, 1e-20, values.data());
    EXPECT_DOUBLE_EQ(values[0], 1.0);
    EXPECT_DOUBLE_EQ(values[1], 1.0 / 3.0);
}
