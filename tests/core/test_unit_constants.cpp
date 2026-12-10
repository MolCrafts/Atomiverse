/// @file tests/core/test_unit_constants.cpp
/// @brief Unit tests of core/unit_constants.h: the enum-dispatched free
///        function `convert(x, from, to)` and its length constant
///        `kAngstromInBohr`.

#include <gtest/gtest.h>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/unit_constants.h"

using namespace ATV;

TEST(UnitConstants, ConvertAngstromToBohrUsesAngstromInBohr) {
    const AccReal bohr = units::convert(AccReal(5.43), units::Length::Angstrom,
                                        units::Length::Bohr);
    EXPECT_NEAR(bohr, 5.43 * units::kAngstromInBohr, 1e-12);
}

TEST(UnitConstants, ConvertBohrToAngstromInvertsAngstromToBohr) {
    const AccReal a = 5.43;
    const AccReal b =
        units::convert(a, units::Length::Angstrom, units::Length::Bohr);
    const AccReal back =
        units::convert(b, units::Length::Bohr, units::Length::Angstrom);
    EXPECT_NEAR(back, a, 1e-12);
}
