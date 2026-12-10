/// @file tests/core/test_physical_units.cpp
/// @brief Unit tests of core/physical_units.h: `PhysicalUnits::from_style`
///        gives each LAMMPS style its physical meaning (real energy per mole,
///        real pressure in atm, nano field in V/nm), read through
///        `units::convert` to SI.

#include <gtest/gtest.h>

#include "atomiverse/core/physical_units.h"

using namespace ATV;

TEST(PhysicalUnits, FromStyleGivesMolarEnergyAndElectricalDefinitions) {
    const auto real = units::PhysicalUnits::from_style("real");
    const auto si = units::PhysicalUnits::from_style("si");
    const auto nano = units::PhysicalUnits::from_style("nano");
    EXPECT_NEAR(units::convert(1., real.energy(), si.energy()),
                4184. / units::avogadro, 1e-35);
    EXPECT_NEAR(units::convert(1., real.pressure(), si.pressure()), 101325.,
                1e-9);
    EXPECT_NEAR(units::convert(1., nano.electric_field(), si.electric_field()),
                1.e9, 1e-6);
}
