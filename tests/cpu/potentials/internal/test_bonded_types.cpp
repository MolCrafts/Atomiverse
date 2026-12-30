#include <gtest/gtest.h>

#include <stdexcept>

#include "atomiverse/cpu/potentials/internal/bonded_types.h"

using ATV::cpu::internal::BondedTypes;

TEST(BondedTypes, ConstructorRejectsAmbiguousAndNegativeKeys)
{
    EXPECT_THROW(BondedTypes({{1, 0, 0}, {1, 1, 0}}), std::invalid_argument);
    EXPECT_THROW(BondedTypes({{1, 0, -1}}), std::invalid_argument);
}

TEST(BondedTypes, CoefficientReturnsKeyOnlyForOwningStyle)
{
    const BondedTypes compact({{1, 0, 0}, {0, 1, 1}});
    EXPECT_EQ(compact.coefficient(1, 0), 0);
    EXPECT_EQ(compact.coefficient(0, 1), 1);
    EXPECT_FALSE(compact.coefficient(0, 0).has_value());
}
