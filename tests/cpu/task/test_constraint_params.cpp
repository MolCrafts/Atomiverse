/// @file tests/cpu/task/test_constraint_params.cpp
/// @brief Unit tests of cpu/task/constraint_params.h: the rule validation of
///        `DistanceConstraintParams` and the expansion-order check of
///        `FixLincsParams`.

#include <gtest/gtest.h>

#include <stdexcept>

#include "atomiverse/cpu/task/constraint_params.h"

using namespace ATV::cpu::task;

TEST(DistanceConstraintParams, ConstrainBondRejectsDuplicateType) {
    FixShakeParams shake{0.5, 1e-7, 371};
    shake.constrain_bond(2, 1.09);
    EXPECT_THROW(shake.constrain_bond(2, 1.2), std::invalid_argument);
}

TEST(FixLincsParams, ConstructorRejectsZeroExpansionOrder) {
    EXPECT_THROW((FixLincsParams{0.125, 1e-9, 77, 0}), std::invalid_argument);
}
