#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/angle_nanotube_bend.h"
#include "cpu/potentials/energy_term_helpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>

namespace
{
using namespace ATV;
using Bend = cpu::AngleNanotubeBend;
constexpr double pi = std::numbers::pi;

struct AngleNanotubeBend : testing::Test
{
    cpu::Context ctx;
    cpu::Frame f = atv_test::potentials::make_pe_fragment();

    void SetUp() override
    {
        ctx.units = units::UnitSystem::lj();
        // Unit legs along x and y give b=pi/2 and Wxy=-dE/db.
        f.span(kAtom_x)[0] = 1;
        f.span(kAtom_x)[1] = f.span(kAtom_x)[2] = 0;
        f.span(kAtom_y)[2] = 1;
        f.meta.get(kStress).fill(0);
    }
};

TEST_F(AngleNanotubeBend, ConstructorRejectsInvalidRows)
{
    EXPECT_THROW(Bend({}), std::invalid_argument);
    constexpr auto mode = Bend::Mode::buckling;
    EXPECT_THROW(Bend({std::tuple{0, 0, 14., mode}}), std::invalid_argument);
    EXPECT_THROW(Bend({std::tuple{-1, 3, 14., mode}}), std::invalid_argument);
    EXPECT_THROW(Bend({std::tuple{1, 3, 14., static_cast<Bend::Mode>(2)}}), std::invalid_argument);
    EXPECT_THROW(Bend({std::tuple{1., 1., 4.}}), std::invalid_argument);
    for (const double value :
         {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(Bend({std::tuple{10, 10, value, mode}}), std::invalid_argument);
        EXPECT_THROW(Bend({value}), std::invalid_argument);
        EXPECT_THROW(Bend({std::tuple{value, 1., 1.}}), std::invalid_argument);
        EXPECT_THROW(Bend({std::tuple{1., value, 1.}}), std::invalid_argument);
        EXPECT_THROW(Bend({std::tuple{1., 1., value}}), std::invalid_argument);
    }
}

TEST_F(AngleNanotubeBend, BuildRecomputesCarbonEnergyInRunUnits)
{
    Bend angle({std::tuple{10, 10, 14., Bend::Mode::harmonic}});
    EXPECT_THROW(angle.build({ctx, f}), std::invalid_argument);
    // Armchair (10,10) circumference = 30 C-C lengths. Volkov and Zhigilei,
    // ACS Nano 4, 6187 (2010): U = D b² / (2 L).
    const double energy = 63.80 * std::pow(30 * 1.421 / (2 * pi), 2.93) * pi * pi / 112;
    constexpr double kcal_per_mol = 1.602176634e-19 * 6.02214076e23 / 4184;
    for (auto style : {units::Style::metal, units::Style::real, units::Style::metal})
    {
        ctx.units = units::from_style(style);
        angle.build({ctx, f});
        f.meta.get(kEnergyAngle) = 0;
        angle.launch({ctx, f, 0, 0, false, false});
        const double expected = style == units::Style::metal ? energy : energy * kcal_per_mol;
        EXPECT_NEAR(f.meta.get(kEnergyAngle), expected, 1.e-12 * expected);
        angle.destroy({ctx, f});
    }
}

TEST_F(AngleNanotubeBend, LaunchEnergyOnlyAtThreshold)
{
    Bend angle({std::tuple{4., 1.25, pi / 2}});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), pi * pi);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyAngle), pi * pi);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);
}

TEST_F(AngleNanotubeBend, LaunchVirialOnlyUsesBuckledMomentAtThreshold)
{
    Bend angle({std::tuple{4., 1.25, pi / 2}});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], -1.25);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 0);
}
} // namespace
