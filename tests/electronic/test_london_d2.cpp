#include "atomiverse/electronic/london_d2.h"
#include <gtest/gtest.h>

using ATV::electronic::LondonD2;

TEST(LondonD2, ConstructorRejectsIncompleteOrUnphysicalInputs) {
    EXPECT_THROW(LondonD2(1, 4, {}), std::invalid_argument);
    EXPECT_THROW(LondonD2(-1, 4, {{1, 1}}), std::invalid_argument);
    EXPECT_THROW(LondonD2(1, NAN, {{1, 1}}), std::invalid_argument);
    EXPECT_THROW(LondonD2(1, 4, {{-1, 1}}), std::invalid_argument);
    EXPECT_THROW(LondonD2(1, 4, {{0, 0}}), std::invalid_argument);
}

TEST(LondonD2, PairMixesInProviderOrderAndConvertsRydbergsOnce) {
    const LondonD2 model(0.5, 10, {{4, 1}, {16, 3}, {0, 2}});
    EXPECT_DOUBLE_EQ(model.pair(0, 1).strength, 2);
    EXPECT_DOUBLE_EQ(model.pair(1, 0).slope, 5);
    EXPECT_DOUBLE_EQ(model.pair(1, 1).strength, 4);
    EXPECT_DOUBLE_EQ(model.pair(0, 2).strength, 0);
    EXPECT_THROW(model.pair(0, 3), std::out_of_range);
}
