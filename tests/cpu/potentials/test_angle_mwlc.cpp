#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/angle_mwlc.h"
#include "cpu/potentials/energy_term_helpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using namespace ATV;

struct AngleWormLikeChain : testing::Test
{
    cpu::Context ctx;
    cpu::Frame f = atv_test::potentials::make_pe_fragment();

    void SetUp() override
    {
        ctx.units = units::UnitSystem::lj();
        // Unit legs along x and y. At the right angle Wxy = -dU/dcos(theta).
        f.span(kAtom_x)[0] = 1;
        f.span(kAtom_x)[1] = f.span(kAtom_x)[2] = 0;
        f.span(kAtom_y)[2] = 1;
        f.meta.get(kStress).fill(0);
    }
};

TEST_F(AngleWormLikeChain, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::AngleWormLikeChain({}, {}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleWormLikeChain({1}, {1, 2}, {1}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleWormLikeChain({1}, {1}, {}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleWormLikeChain({1}, {1}, {1}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleWormLikeChain({INFINITY}, {1}, {1}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleWormLikeChain({1}, {NAN}, {1}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleWormLikeChain({1}, {1}, {-INFINITY}, {1}), std::invalid_argument);
    for (double t : {0., -1., static_cast<double>(NAN), static_cast<double>(INFINITY)})
        EXPECT_THROW(cpu::AngleWormLikeChain({1}, {1}, {1}, {t}), std::invalid_argument);
}

TEST_F(AngleWormLikeChain, LaunchRejectsUnknownType)
{
    cpu::AngleWormLikeChain angle({1}, {1}, {0}, {1});
    f.span(kAtom_angle_type)(1, 0) = 1;
    angle.build({ctx, f});
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST_F(AngleWormLikeChain, LaunchRejectsPeriodicCoincidence)
{
    cpu::AngleWormLikeChain angle({1}, {1}, {0}, {1});
    f.span(kAtom_y)[2] = 40;
    angle.build({ctx, f});
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST_F(AngleWormLikeChain, LaunchEqualStiffnessReducesToCosineEnergyOnly)
{
    // The two states share K(1 + cos theta), so the mixture cancels.
    cpu::AngleWormLikeChain angle({3}, {3}, {-2}, {1});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 3);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyAngle), 3);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);
}

TEST_F(AngleWormLikeChain, LaunchVirialOnlyAtEqualPopulations)
{
    // At K1 = K2 + mu both weights coincide and the slope is their mean stiffness.
    cpu::AngleWormLikeChain angle({5}, {1}, {4}, {1});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], -3);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 0);
}

TEST_F(AngleWormLikeChain, LaunchRetainsLowerStateWhenBothWeightsUnderflow)
{
    // At zero bend the partition sum is 2. At s=1 only the melted state survives.
    cpu::AngleWormLikeChain angle({3000}, {1000}, {0}, {1});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 1000 + std::numbers::ln2);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], -1000);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], -1000);
}

TEST_F(AngleWormLikeChain, LaunchStraightHasZeroEnergyAndForceForStrongMelting)
{
    f.span(kAtom_x)[2] = -1;
    f.span(kAtom_y)[2] = 0;
    cpu::AngleWormLikeChain angle({5}, {1}, {-2000}, {1});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 0);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], 0);
}

TEST_F(AngleWormLikeChain, LaunchMatchesTwoStateSumAtPopulationBoundaries)
{
    // At a right angle s = 1. Swap the two levels and compare with the
    // Boltzmann sum and its exact derivative on both sides of each boundary.
    for (double gap : {0., 0.03125, 0.09375, 0.7, 3.4, 15.25, 37.99, 38., 40., 700.})
    {
        for (bool swap : {false, true})
        {
            const double k1 = swap ? gap : 0.;
            const double k2 = swap ? 0. : gap;
            cpu::AngleWormLikeChain angle({k1}, {k2}, {0.}, {1.});
            f.meta.get(kEnergy) = f.meta.get(kEnergyAngle) = 0;
            f.meta.get(kStress).fill(0);
            angle.build({ctx, f});
            angle.launch({ctx, f, 0, 0, false, true});
            const double z = std::exp(-gap);
            EXPECT_NEAR(f.meta.get(kEnergyAngle), -std::log((1 + z) / 2), 1e-14);
            const double slope = gap * z / (1 + z);
            EXPECT_NEAR(-f.meta.get(kStress)[3], slope, 1e-14 * slope);
            angle.destroy({ctx, f});
        }
    }
}

TEST_F(AngleWormLikeChain, BuildRebindsThermalEnergy)
{
    // At s=1, K1=ln 2 and a flat melted state give intact probability
    // 1/3 in reduced units and below representable precision at 1 K in eV.
    cpu::AngleWormLikeChain angle({std::numbers::ln2}, {0}, {0}, {1});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], -std::numbers::ln2 / 3);
    angle.destroy({ctx, f});
    ctx.units = units::from_style("metal");
    f.meta.get(kStress).fill(0);
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], 0);
}
} // namespace
