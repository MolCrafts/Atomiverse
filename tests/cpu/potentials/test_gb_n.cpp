#include "atomiverse/cpu/potentials/gb_n.h"
#include "gb_obc_helpers.h"
#include <gtest/gtest.h>

using namespace ATV;
using cpu::GbN;

TEST(GbN, ConstructorRejectsInvalidTablesAndSettings)
{
    atv_test::checkConstructorRejectsInvalidTablesAndSettings<GbN>();
    EXPECT_THROW(GbN({1}, {1}, static_cast<GbN::Mode>(3), 5), std::invalid_argument);
}

TEST(GbN, LaunchRejectsPeriodicCutoffBeyondHalfWidth)
{
    atv_test::checkLaunchRejectsPeriodicCutoffBeyondHalfWidth<GbN>();
}

TEST(GbN, LaunchKeepsTheSoluteWholeInASmallCell) { atv_test::checkLaunchKeepsTheSoluteWholeInASmallCell<GbN>(); }

TEST(GbNeck, ConstructorInterpolatesDirectedParameters)
{
    // OpenMM 8.6.1.dev-b399af4, GBSAGBnForce d0 and m0 in Å and Å^-1.
    // Rows 20 and 0, columns 0 and 20, followed by the 12–13 interval.
    const cpu::internal::GbNeck endpoints{1, 2, 1};
    EXPECT_DOUBLE_EQ(endpoints.ij.center, 3.22855);
    EXPECT_DOUBLE_EQ(endpoints.ji.center, 3.4136);
    EXPECT_DOUBLE_EQ(endpoints.ij.amplitude, 0.361825 * 0.0609642);
    EXPECT_DOUBLE_EQ(endpoints.ji.amplitude, 0.361825 * 0.00614589);
    const cpu::internal::GbNeck between{1.637, 1, 1};
    EXPECT_NEAR(between.ij.center, 0.26 * 2.96141 + 0.74 * 3.0184, 1e-14);
    EXPECT_NEAR(between.ji.center, 0.26 * 2.83446 + 0.74 * 2.88335, 1e-14);
    EXPECT_NEAR(between.ij.amplitude, 0.361825 * (0.26 * 0.0114047 + 0.74 * 0.0104906), 1e-16);
}

TEST(GbNeck, TermReturnsNegativeRadialDerivative)
{
    // At one Å from the peak, D = 2.3 and dD/dr = 38 per nm.
    const cpu::internal::GbNeck::Direction peak{0.3, 2};
    EXPECT_NEAR(peak.term<false>(0.4, 10), 2 / 2.3, 1e-14);
    EXPECT_NEAR(peak.term<true>(0.4, 10), 76 / (2.3 * 2.3), 1e-13);
}

TEST(GbN, GbnRadiusHasAnalyticIsolatedSlope)
{
    // With no other atoms, tanh(0) = 0 and P'(0) = alpha.
    const auto value = cpu::internal::gbn_radius(1.5, 1.41, 0);
    EXPECT_DOUBLE_EQ(value.radius, 1.41);
    EXPECT_DOUBLE_EQ(value.chain, 1.41 * 1.41 * 1.41 * 1.09511284 / 1.5);
}

TEST(GbN, LaunchRejectsInvalidParticleData)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(20);
    frame.span(kAtom_x)[1] = 3;
    frame.span(kAtom_tag)[1] = 1;
    test::ListedFrame fixture(frame, 5);
    fixture.context.units = units::from_style("real");
    GbN gb({1.5}, {0.8});
    gb.build({fixture.context, frame});
    const cpu::LaunchContext ctx{fixture.context, frame, 0, 0};
    frame.span(kAtom_type)[1] = 1;
    EXPECT_THROW(gb.launch(ctx), std::invalid_argument);
    frame.span(kAtom_type)[1] = 0;
    frame.span(kAtom_charge)[1] = std::numeric_limits<StorageReal>::infinity();
    EXPECT_THROW(gb.launch(ctx), std::invalid_argument);
    frame.span(kAtom_charge)[1] = 0;
    frame.span(kAtom_x)[1] = std::numeric_limits<StorageReal>::quiet_NaN();
    EXPECT_THROW(gb.launch(ctx), std::invalid_argument);
    frame.span(kAtom_x)[1] = 0;
    EXPECT_THROW(gb.launch(ctx), std::invalid_argument);
}

TEST(GbN, LaunchCountsOneUnwrappedPairAndItsVirial)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(20);
    frame.span(kAtom_x)[0] = 19;
    frame.span(kAtom_x)[1] = 22;
    frame.span(kAtom_tag)[1] = 1;
    test::ListedFrame fixture(frame, 5);
    fixture.context.units = units::from_style("real");
    GbN gb({1.5}, {0.8});
    gb.build({fixture.context, frame});
    gb.launch({fixture.context, frame, 0, 0});
    // The two neutral atoms exert equal and opposite ACE forces across
    // the face. W_xx uses their unwrapped separation of 3 Å.
    const auto fx = frame.span(kAtom_fx);
    EXPECT_NE(fx[0], 0);
    EXPECT_DOUBLE_EQ(fx[0], -fx[1]);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], 3 * fx[1]);
}

TEST(GbN, LaunchExcludesScreeningAtCutoff)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(20);
    frame.span(kAtom_x)[1] = 5;
    frame.span(kAtom_tag)[1] = 1;
    test::ListedFrame fixture(frame, 6);
    fixture.context.units = units::from_style("real");
    GbN gb({1.5}, {0.8}, GbN::Mode::CutoffNonPeriodic, 5);
    gb.build({fixture.context, frame});
    gb.launch({fixture.context, frame, 0, 0});
    EXPECT_DOUBLE_EQ(gb.born_radii()[0], 1.41);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 0);
}
