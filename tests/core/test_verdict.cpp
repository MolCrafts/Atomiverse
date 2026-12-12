/// @file tests/core/test_verdict.cpp
/// @brief Unit tests of core/verdict.h: the severity ordering of `Verdict`
///        as composed by the free function `worse_of`.

#include <gtest/gtest.h>

#include "atomiverse/core/verdict.h"

using ATV::Verdict;
using ATV::worse_of;

TEST(Verdict, WorseOfOrdersContinueConvergedStop) {
    EXPECT_EQ(worse_of(Verdict::Continue, Verdict::Converged),
              Verdict::Converged);
    EXPECT_EQ(worse_of(Verdict::Converged, Verdict::Stop), Verdict::Stop);
    EXPECT_EQ(worse_of(Verdict::Stop, Verdict::Converged), Verdict::Stop);
    EXPECT_EQ(worse_of(Verdict::Continue, Verdict::Continue),
              Verdict::Continue);
    // Idempotent and order-independent. CPU convergence uses its own contract.
    EXPECT_EQ(worse_of(Verdict::Stop, Verdict::Stop), Verdict::Stop);
}
