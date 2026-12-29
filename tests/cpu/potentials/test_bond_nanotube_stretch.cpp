#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/bond_nanotube_stretch.h"
#include "cpu/potentials/force_determinism_helpers.h"

#include <gtest/gtest.h>
#include <limits>
#include <numbers>

using namespace ATV;

namespace
{
using cpu::BondNanotubeStretch;

TEST(BondNanotubeStretch, ConstructorRejectsInvalidRows)
{
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double infinity = std::numeric_limits<double>::infinity();
    EXPECT_THROW(BondNanotubeStretch({}), std::invalid_argument);
    for (auto row : {std::tuple{0, 0, 14.}, std::tuple{-2, 3, 14.}, std::tuple{1, -1, 14.}})
        EXPECT_THROW(BondNanotubeStretch({row}), std::invalid_argument);
    for (double value : {0., -1., infinity, nan})
    {
        EXPECT_THROW(BondNanotubeStretch({std::tuple{10, 10, value}}), std::invalid_argument);
        EXPECT_THROW(BondNanotubeStretch({std::pair{value, 1.}}), std::invalid_argument);
        EXPECT_THROW(BondNanotubeStretch({std::pair{1., value}}), std::invalid_argument);
    }
}

TEST(BondNanotubeStretch, BuildRecomputesCarbonRigidityInRunUnits)
{
    cpu::Context ctx;
    auto frame = atv_test::potentials::jittered_chain(2, 1., 64.);
    frame.span(kAtom_x)[0] = 0;
    frame.span(kAtom_x)[1] = 15;
    for (auto key : {kAtom_y, kAtom_z})
        frame.span(key)[0] = frame.span(key)[1] = 0;
    frame.span(kAtom_bond_type)(0, 0) = 1;
    BondNanotubeStretch bond({std::pair{32., 14.}, std::tuple{10, 10, 14.}});
    ctx.units = units::UnitSystem::lj();
    EXPECT_THROW(bond.build({ctx, frame}), std::invalid_argument);

    // For an armchair (10,10) tube the circumference is 30 C-C lengths.
    // Zhigilei et al., Phys. Rev. B 71, 165417 (2005). A one-Å extension costs A/(2r0).
    constexpr double radius = 30 * 1.421 / (2 * std::numbers::pi);
    constexpr double energy = (86.64 + 100.56 * radius) / 28;
    constexpr double kcal_per_mol = 1.602176634e-19 * 6.02214076e23 / 4184;
    for (auto style : {units::Style::metal, units::Style::real, units::Style::metal})
    {
        ctx.units = units::from_style(style);
        bond.build({ctx, frame});
        frame.meta.get(kEnergy) = 0;
        bond.launch({ctx, frame, 0, 0, false, false});
        EXPECT_NEAR(frame.meta.get(kEnergy), style == units::Style::metal ? energy : energy * kcal_per_mol, 1.e-11);
        bond.destroy({ctx, frame});
    }
}

TEST(BondNanotubeStretch, LaunchSeparatesCustomForcesAndVirialInReducedUnits)
{
    cpu::Context ctx;
    ctx.units = units::UnitSystem::lj();
    auto frame = atv_test::potentials::jittered_chain(2, 1., 16.);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        frame.span(key)[0] = frame.span(key)[1] = 0;
    BondNanotubeStretch bond({std::pair{3., 2.}});
    bond.build({ctx, frame});
    // K(r-r0)^2 at overlap. The radial direction is undefined.
    frame.meta.get(kEnergyBond) = 0;
    frame.span(kAtom_fx)[0] = frame.span(kAtom_fx)[1] = 0;
    bond.launch({ctx, frame});
    EXPECT_EQ(frame.meta.get(kEnergyBond), 12.);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 0.);
    EXPECT_EQ(frame.span(kAtom_fx)[1], 0.);
    // At r = 3 the second endpoint feels -6, giving a virial of -18.
    frame.span(kAtom_x)[1] = 3;
    frame.meta.get(kStress)[0] = 0;
    bond.launch({ctx, frame, 0, 0, false, true});
    EXPECT_EQ(frame.meta.get(kStress)[0], -18.);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 0.);
    EXPECT_EQ(frame.span(kAtom_fx)[1], 0.);
    bond.launch({ctx, frame, 0, 0, true, false});
    EXPECT_EQ(frame.meta.get(kStress)[0], -18.);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 6.);
    EXPECT_EQ(frame.span(kAtom_fx)[1], -6.);
    bond.destroy({ctx, frame});
}
} // namespace
