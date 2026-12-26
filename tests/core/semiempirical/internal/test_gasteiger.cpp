#include "atomiverse/core/semiempirical/internal/gasteiger.h"
#include <gtest/gtest.h>

using ATV::semiempirical::internal::GasGraph;

TEST(GasGraph, ConstructorRejectsInvalidConnectivity) {
    const std::vector<int> types{0, 0, 0, 0};
    const std::vector<int> first{0, 1, 2};
    for (const std::vector<int>& second : std::vector<std::vector<int>>{
             {1, 2, 4}, {1, 1, 3}, {1, 0, 3}, {1, 2, 0}})
        EXPECT_THROW(GasGraph(types, first, second), std::invalid_argument);
}
