/// @file tests/cpu/scf/test_scf_guess.cpp
/// @brief Unit tests of cpu/scf/scf_guess.h: the `SCFInitialGuess` carrier
///        starts with neither spin channel set (an SCF only takes a guess
///        channel whose flag is set).

#ifdef ATV_HAS_HF

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/scf_guess.h"

using namespace ATV;

TEST(SCFInitialGuess, ConstructorLeavesAlphaAndBetaUnset) {
    cpu::scf::SCFInitialGuess guess;
    EXPECT_FALSE(guess.has_alpha);
    EXPECT_FALSE(guess.has_beta);

    guess.P_alpha = xt::xtensor<double, 2>::from_shape({2, 2});
    guess.P_alpha.fill(0.5);
    guess.has_alpha = true;
    EXPECT_TRUE(guess.has_alpha);
    EXPECT_DOUBLE_EQ(guess.P_alpha(1, 1), 0.5);
}

#endif
