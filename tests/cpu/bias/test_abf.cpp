/// @file tests/cpu/bias/test_abf.cpp
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/abf.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"

namespace
{
using namespace ATV;
using cpu::bias::DistanceCV;

class ABF : public ::testing::Test
{
  protected:
    cpu::Frame frame{2};
    cpu::Context runtime;
    cpu::bias::ABF bias{DistanceCV{1, 2}, 2, 5, 3, 1.5, 4};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(24);
        frame.span(kAtom_tag)[0] = 1;
        frame.span(kAtom_tag)[1] = 2;
        frame.span(kAtom_x)[0] = 3;
        bias.build({runtime, frame});
    }
};

TEST_F(ABF, LaunchProjectsForceDifferenceAndRampsAfterHalfTheSamples)
{
    // U = 2(r-2)^2 at r=3. Radial force -4 plus 2 kBT/r = -3.
    // Common x force 6 and transverse y forces must drop out.
    for (double b : {0., 0., 1.5, 3., 3.})
    {
        frame.span(kAtom_fx)[0] = 2;
        frame.span(kAtom_fx)[1] = 10;
        frame.span(kAtom_fy)[0] = 9;
        frame.span(kAtom_fy)[1] = -9;
        bias.launch({runtime, frame, 0, 0});
        EXPECT_DOUBLE_EQ(bias.last_bias_force(), b);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 2 + b);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], 10 - b);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 9);
    }
    EXPECT_EQ(bias.counts(), (std::vector<BigInt>{0, 5, 0}));
    EXPECT_EQ(bias.mean_forces(), (std::vector<double>{0, -3, 0}));
}

TEST_F(ABF, ConstructorRejectsInvalidHistogramOrRamp)
{
    const DistanceCV cv{1, 2};
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(cpu::bias::ABF(cv, -1, 5, 3, 1, 1), std::invalid_argument);
    EXPECT_THROW(cpu::bias::ABF(cv, nan, 5, 3, 1, 1), std::invalid_argument);
    EXPECT_THROW(cpu::bias::ABF(cv, 2, inf, 3, 1, 1), std::invalid_argument);
    EXPECT_THROW(cpu::bias::ABF(cv, 2, 2, 3, 1, 1), std::invalid_argument);
    EXPECT_THROW(cpu::bias::ABF(cv, 2, 1, 3, 1, 1), std::invalid_argument);
    EXPECT_THROW(cpu::bias::ABF(cv, 0, std::numeric_limits<double>::denorm_min(), 3, 1, 1), std::invalid_argument);
    EXPECT_THROW(cpu::bias::ABF(cv, 2, 5, 0, 1, 1), std::invalid_argument);
    EXPECT_THROW(cpu::bias::ABF(cv, 2, 5, 3, 0, 1), std::invalid_argument);
    EXPECT_THROW(cpu::bias::ABF(cv, 2, 5, 3, inf, 1), std::invalid_argument);
    EXPECT_THROW(cpu::bias::ABF(cv, 2, 5, 3, 1, -1), std::invalid_argument);
}

TEST_F(ABF, BuildRequiresUniqueLocalTags)
{
    cpu::bias::ABF other{DistanceCV{1, 2}, 0, 5, 1, 1, 1};
    frame.span(kAtom_tag)[1] = 3;
    EXPECT_THROW(other.build({runtime, frame}), std::runtime_error);
    frame.span(kAtom_tag)[1] = 1;
    EXPECT_THROW(other.build({runtime, frame}), std::runtime_error);
}

TEST_F(ABF, BuildRequiresSingleRankAndSingleTimeStep)
{
    cpu::bias::ABF other{DistanceCV{1, 2}, 0, 5, 1, 1, 1};
    runtime.mpi_size = 2;
    EXPECT_THROW(other.build({runtime, frame}), std::invalid_argument);
    runtime.mpi_size = 1;
    const md::Respa schedule({2});
    runtime.md.respa = &schedule;
    EXPECT_THROW(other.build({runtime, frame}), std::invalid_argument);
}

TEST_F(ABF, DestroyPreservesResultsUntilTheNextBuild)
{
    bias.launch({runtime, frame, 0, 0});
    cpu::Context second;
    EXPECT_THROW(bias.build({second, frame}), std::runtime_error);
    bias.destroy({runtime, frame});
    EXPECT_EQ(bias.counts()[1], 1);
    EXPECT_DOUBLE_EQ(bias.mean_forces()[1], 1);
    bias.build({second, frame});
    EXPECT_EQ(bias.counts()[1], 0);
    EXPECT_DOUBLE_EQ(bias.mean_forces()[1], 0);
}

TEST_F(ABF, LaunchUsesLeftClosedBinsAndExcludesUpperBound)
{
    const auto visit = [&](double r) {
        frame.span(kAtom_x)[0] = r;
        frame.span(kAtom_fx)[0] = frame.span(kAtom_fx)[1] = 0;
        bias.launch({runtime, frame, 0, 0});
    };
    visit(std::nextafter(2., 0.));
    EXPECT_EQ(bias.counts()[0], 0);
    visit(2);
    visit(std::nextafter(3., 0.));
    EXPECT_EQ(bias.counts()[0], 2);
    visit(3);
    visit(std::nextafter(3., 4.));
    EXPECT_EQ(bias.counts()[1], 2);
    visit(4);
    visit(std::nextafter(5., 0.));
    visit(4);
    EXPECT_LT(bias.last_bias_force(), 0);
    visit(5);
    EXPECT_DOUBLE_EQ(bias.last_bias_force(), 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 0);
    EXPECT_EQ(bias.counts(), (std::vector<BigInt>{2, 2, 3}));
    // Mean of 3/r at 4, just below 5, and 4.
    EXPECT_DOUBLE_EQ(bias.mean_forces()[2], 0.7);
}

TEST_F(ABF, LaunchRejectsSingularGeometryAndInvalidForcesBeforeSampling)
{
    frame.span(kAtom_x)[0] = 0;
    EXPECT_THROW(bias.launch({runtime, frame, 0, 0}), std::runtime_error);
    frame.span(kAtom_x)[0] = 3;
    frame.span(kAtom_fy)[0] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(bias.launch({runtime, frame, 0, 0}), std::runtime_error);
    EXPECT_EQ(bias.counts(), (std::vector<BigInt>{0, 0, 0}));
    EXPECT_EQ(bias.mean_forces(), (std::vector<double>{0, 0, 0}));
}

TEST_F(ABF, LaunchFollowsReorderedTagsAcrossThePeriodicBoundary)
{
    cpu::bias::ABF instant{DistanceCV{1, 2}, 2, 5, 3, 1.5, 1};
    instant.build({runtime, frame});
    std::swap(frame.span(kAtom_tag)[0], frame.span(kAtom_tag)[1]);
    frame.rebuild_tag_index(0, 2);
    frame.span(kAtom_x)[0] = 21;
    instant.launch({runtime, frame, 0, 0});
    EXPECT_DOUBLE_EQ(instant.last_cv(), 3);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], -1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 1);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], -3);
}

TEST_F(ABF, LaunchSeparatesSamplingFromForceAndStressRequests)
{
    cpu::bias::ABF instant{DistanceCV{1, 2}, 2, 5, 3, 1.5, 1};
    instant.build({runtime, frame});
    instant.launch({runtime, frame, 0, 0, true, false});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], -1);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], 0);
    instant.launch({runtime, frame, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], -1);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], -3);
    runtime.exec.initializing_forces = true;
    frame.span(kAtom_fx)[0] = 7;
    instant.initialize_forces({runtime, frame, 0, 0});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 6);
    runtime.exec.initializing_forces = false;
    runtime.exec.trial_evaluation = true;
    instant.launch({runtime, frame, 0, 0});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 5);
    EXPECT_EQ(instant.counts()[1], 1);
    EXPECT_DOUBLE_EQ(instant.mean_forces()[1], 1);
}

} // namespace
