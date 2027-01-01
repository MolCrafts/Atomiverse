/// @file tests/cpu/semiempirical/internal/test_dftb3_density_forces.cpp
/// @brief Periodic 3ob forces across cell boundaries and in different frame units.

#include <string_view>

#include <gtest/gtest.h>

#include "cpu/semiempirical/internal/dftb3_density_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_test::semiempirical::dftb3;

TEST(Dftb3Density, PublishPreservesForcesAcrossCellBoundaries)
{
    const auto& expected = kmesh_pins()[0].full;
    for (bool oxygen_only : {true, false})
    {
        SCOPED_TRACE(oxygen_only);
        auto frame = periodic_water();
        for (int i = 0; i < (oxygen_only ? 1 : frame.nlocal()); ++i)
        {
            frame.span(kAtom_x)[i] += oxygen_only ? .41 : 4.75;
            frame.span(kAtom_y)[i] += oxygen_only ? 4.9 : -.8;
            frame.span(kAtom_z)[i] += oxygen_only ? 0. : 5.03;
        }
        update_density(frame, electronic::MonkhorstPack{{3, 1, 1}}, expected);
        expected.expect_forces(frame);
        for (int i = 0; i < frame.nlocal(); ++i)
            frame.span(kAtom_fx)[i] = 42.;
        update_density(frame, electronic::MonkhorstPack{{3, 1, 1}}, expected, false);
        for (int i = 0; i < frame.nlocal(); ++i)
            EXPECT_EQ(frame.span(kAtom_fx)[i], 42.);
        expected.expect_energy_and_charges(frame);
    }
}

TEST(Dftb3Density, PublishUsesFullImageRowsInFrameUnits)
{
    const auto& expected = kmesh_pins()[0].full;
    for (std::string_view style : {"metal", "electron"})
    {
        SCOPED_TRACE(style);
        auto frame = units::convert(periodic_water(), style);
        const auto run = units::from_style(style);
        update_density(frame, electronic::MonkhorstPack{{3, 1, 1}}, expected, true, &run);
        const auto result = units::convert(frame, "electronic");
        expected.expect_energy_and_charges(result);
        expected.expect_forces(result);
    }
}
