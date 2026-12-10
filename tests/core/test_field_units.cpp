/// @file tests/core/test_field_units.cpp
/// @brief Unit tests of core/field_units.h: the free function `field_unit`
///        that gives every canonical atom column (`AtomFieldId`) its unit.
#include <gtest/gtest.h>

#include <stdexcept>

#include "atomiverse/core/field_units.h"
#include "atomiverse/core/physical_units.h"

using namespace ATV;

TEST(FieldUnits, FieldUnitInterpretsEveryCanonicalAtomColumn) {
    const auto u = units::UnitContext::from_style("real");
    for (unsigned i = 0; i < static_cast<unsigned>(AtomFieldId::COUNT); ++i)
        EXPECT_NO_THROW(units::field_unit(static_cast<AtomFieldId>(i), u));
    EXPECT_EQ(units::field_unit(AtomFieldId::fx, u).dimension,
              u.force().dimension);
    EXPECT_EQ(units::field_unit(AtomFieldId::image, u).dimension,
              units::Dimension{});
    EXPECT_THROW(units::field_unit(AtomFieldId::COUNT, u),
                 std::invalid_argument);
}
