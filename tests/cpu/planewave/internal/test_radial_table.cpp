#include "atomiverse/cpu/planewave/internal/radial_table.h"
#include <gtest/gtest.h>

using ATV::cpu::pw::internal::RadialTable;

TEST(RadialTable, LookupInterpolatesBothParitiesAndReusesOverlappingNodes) {
    RadialTable<2> table(3, {1, -1}, 64);
    int evaluations = 0;
    const auto sample = [&](double q) {
        EXPECT_GE(q, 0);
        ++evaluations;
        return RadialTable<2>::Sample{std::cos(3 * q), -3 * std::sin(3 * q)};
    };
    for (double q : {0., .001, .015, .029, .031, .041}) {
        const auto pair = table.lookup(q, sample);
        EXPECT_NEAR(pair[0], std::cos(3 * q), 2e-15);
        EXPECT_NEAR(pair[1], -3 * std::sin(3 * q), 2e-15);
    }
    EXPECT_EQ(evaluations, 8);
    EXPECT_THROW(table.lookup(-.01, sample), std::invalid_argument);
}

TEST(RadialTable, LookupIntegratesIsolatedMomentaDirectly) {
    RadialTable<1> table(3, {1}, 9);
    int evaluations = 0;
    const auto result = table.lookup(.015, [&](double q) {
        ++evaluations;
        EXPECT_DOUBLE_EQ(q, .015);
        return RadialTable<1>::Sample{std::cos(q)};
    });
    EXPECT_EQ(evaluations, 1);
    EXPECT_DOUBLE_EQ(result[0], std::cos(.015));
}
