#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/angle_mwlc.h"
#include "cpu/potentials/energy_term_helpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using namespace ATV;

struct AngleMWLC : testing::Test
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

TEST_F(AngleMWLC, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::AngleMWLC({}, {}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleMWLC({1}, {1, 2}, {1}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleMWLC({1}, {1}, {}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleMWLC({1}, {1}, {1}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleMWLC({INFINITY}, {1}, {1}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleMWLC({1}, {NAN}, {1}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleMWLC({1}, {1}, {-INFINITY}, {1}), std::invalid_argument);
    for (double t : {0., -1., static_cast<double>(NAN), static_cast<double>(INFINITY)})
        EXPECT_THROW(cpu::AngleMWLC({1}, {1}, {1}, {t}), std::invalid_argument);
}

TEST_F(AngleMWLC, LaunchRejectsUnknownType)
{
    cpu::AngleMWLC angle({1}, {1}, {0}, {1});
    f.span(kAtom_angle_type)(1, 0) = 1;
    angle.build({ctx, f});
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST_F(AngleMWLC, LaunchRejectsPeriodicCoincidence)
{
    cpu::AngleMWLC angle({1}, {1}, {0}, {1});
    f.span(kAtom_y)[2] = 40;
    angle.build({ctx, f});
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST_F(AngleMWLC, LaunchEqualStiffnessReducesToCosineEnergyOnly)
{
    // The two states share K(1 + cos theta), so the mixture cancels.
    cpu::AngleMWLC angle({3}, {3}, {-2}, {1});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 3);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyAngle), 3);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);
}

TEST_F(AngleMWLC, LaunchVirialOnlyAtEqualPopulations)
{
    // At K1 = K2 + mu both weights coincide and the slope is their mean stiffness.
    cpu::AngleMWLC angle({5}, {1}, {4}, {1});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], -3);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 0);
}

TEST_F(AngleMWLC, LaunchRetainsLowerStateWhenBothWeightsUnderflow)
{
    // At zero bend the partition sum is 2. At s=1 only the melted state survives.
    cpu::AngleMWLC angle({3000}, {1000}, {0}, {1});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 1000 + std::numbers::ln2);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], -1000);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], -1000);
}

TEST_F(AngleMWLC, LaunchStraightHasZeroEnergyAndForceForStrongMelting)
{
    f.span(kAtom_x)[2] = -1;
    f.span(kAtom_y)[2] = 0;
    cpu::AngleMWLC angle({5}, {1}, {-2000}, {1});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 0);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], 0);
}

TEST_F(AngleMWLC, BuildRebindsThermalEnergy)
{
    // At s=1, K1=ln 2 and a flat melted state give intact probability
    // 1/3 in reduced units and below representable precision at 1 K in eV.
    cpu::AngleMWLC angle({std::numbers::ln2}, {0}, {0}, {1});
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
