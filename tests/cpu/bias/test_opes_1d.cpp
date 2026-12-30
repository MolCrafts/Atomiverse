#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/opes_1d.h"
#include "atomiverse/cpu/component/context.h"

namespace
{
using namespace ATV;
using cpu::bias::DistanceCV;

struct OPES1D : ::testing::Test
{
    cpu::Frame frame{2};
    cpu::Context runtime;
    cpu::bias::OPES1D bias{std::make_unique<DistanceCV>(1, 2), 0.5, 1, 4, 5, 2};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(80);
        frame.span(kAtom_tag)[0] = 1;
        frame.span(kAtom_tag)[1] = 2;
        frame.span(kAtom_x)[0] = 2;
        bias.build({runtime, frame});
    }
};

TEST_F(OPES1D, ConstructorRejectsMissingCoordinateAndInvalidParameters)
{
    using Bias = cpu::bias::OPES1D;
    EXPECT_THROW(Bias(nullptr, 1, 1, 1), std::invalid_argument);
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(Bias(std::make_unique<DistanceCV>(1, 2), bad, 1, 1), std::invalid_argument);
        EXPECT_THROW(Bias(std::make_unique<DistanceCV>(1, 2), 1, bad, 1), std::invalid_argument);
        EXPECT_THROW(Bias(std::make_unique<DistanceCV>(1, 2), 1, 1, bad), std::invalid_argument);
        EXPECT_THROW(Bias(std::make_unique<DistanceCV>(1, 2), 1, 1, 1, bad), std::invalid_argument);
    }
    EXPECT_THROW(Bias(std::make_unique<DistanceCV>(1, 2), 1, 1, 1, 1), std::invalid_argument);
    EXPECT_THROW(Bias(std::make_unique<DistanceCV>(1, 2), 1, 1, 1, 2, 0), std::invalid_argument);
}

TEST_F(OPES1D, BuildRejectsSharedOwnershipMultipleRanksAndRespa)
{
    cpu::Context other;
    EXPECT_THROW(bias.build({other, frame}), std::runtime_error);
    bias.destroy({runtime, frame});
    other.mpi_size = 2;
    EXPECT_THROW(bias.build({other, frame}), std::invalid_argument);
    other.mpi_size = 1;
    const md::Respa schedule({2});
    other.md.respa = &schedule;
    EXPECT_THROW(bias.build({other, frame}), std::invalid_argument);
}

TEST_F(OPES1D, BuildClearsHistoryAndDiagnosticsAfterRelease)
{
    for (int i = 0; i < 3; ++i)
        bias.launch({runtime, frame});
    bias.destroy({runtime, frame});
    ASSERT_EQ(bias.n_kernels(), 1);
    EXPECT_DOUBLE_EQ(bias.weight_sum(), 1);
    bias.build({runtime, frame});
    EXPECT_EQ(bias.n_kernels(), 0);
    EXPECT_TRUE(bias.weights().empty());
    EXPECT_DOUBLE_EQ(bias.weight_sum(), 0);
    EXPECT_DOUBLE_EQ(bias.normalization(), 0);
    EXPECT_DOUBLE_EQ(bias.last_cv(), 0);
    EXPECT_DOUBLE_EQ(bias.last_bias_energy(), 0);
    EXPECT_DOUBLE_EQ(bias.last_bias_gradient(), 0);
}

TEST_F(OPES1D, LaunchFreezesClockForSetupAndTrialsAndHonorsOutputRequests)
{
    bias.launch({runtime, frame});
    bias.launch({runtime, frame});
    runtime.exec.initializing_forces = true;
    bias.launch({runtime, frame});
    runtime.exec.initializing_forces = false;
    runtime.exec.trial_evaluation = true;
    bias.launch({runtime, frame});
    ASSERT_EQ(bias.n_kernels(), 0);
    runtime.exec.trial_evaluation = false;
    bias.launch({runtime, frame});
    ASSERT_EQ(bias.n_kernels(), 1);
    // Invernizzi & Parrinello (2020) Eq. 8, SI 9,10: R=exp(-1/8), epsilon=exp(-5).
    frame.span(kAtom_x)[0] = 2.25;
    frame.span(kAtom_fx)[0] = 7;
    frame.meta.get(kStress)[0] = 3;
    frame.meta.get(kEnergy) = 1;
    runtime.exec.trial_evaluation = true;
    bias.launch({runtime, frame, 0, 0, false, false});
    EXPECT_NEAR(frame.meta.get(kEnergy), 1 - 0.0939151244765328, 1e-13);
    EXPECT_NEAR(bias.last_bias_gradient(), -0.7939382069857114, 1e-13);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 7);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], 3);
    bias.launch({runtime, frame, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 7);
    EXPECT_NEAR(frame.meta.get(kStress)[0], 3 + 2.25 * 0.7939382069857114, 1e-13);
    bias.launch({runtime, frame, 0, 0, true, false});
    EXPECT_NEAR(frame.span(kAtom_fx)[0], 7 + 0.7939382069857114, 1e-13);
    EXPECT_NEAR(frame.meta.get(kStress)[0], 3 + 2.25 * 0.7939382069857114, 1e-13);
}

TEST_F(OPES1D, LaunchRejectsSingularAndNonfiniteCoordinatesBeforeDeposit)
{
    bias.launch({runtime, frame});
    bias.launch({runtime, frame});
    frame.span(kAtom_x)[0] = 0;
    EXPECT_THROW(bias.launch({runtime, frame}), std::runtime_error);
    frame.span(kAtom_x)[0] = std::numeric_limits<StorageReal>::quiet_NaN();
    EXPECT_THROW(bias.launch({runtime, frame}), std::runtime_error);
    EXPECT_EQ(bias.n_kernels(), 0);
}

TEST_F(OPES1D, LaunchUsesCustomCartesianCoordinateAndGradient)
{
    struct Axial : DistanceCV
    {
        using DistanceCV::DistanceCV;
        double evaluate(const cpu::Frame& f, double* grad) const override
        {
            if (grad)
            {
                std::fill_n(grad, 3 * f.nlocal(), 0.);
                grad[0] = 1;
                grad[3] = -1;
            }
            return f.span(kAtom_x)[0] - f.span(kAtom_x)[1];
        }
    };
    cpu::bias::OPES1D axial(std::make_unique<Axial>(1, 2), 0.5, 1, 4, 5, 1);
    axial.build({runtime, frame});
    frame.span(kAtom_y)[0] = 1;
    axial.launch({runtime, frame});
    axial.launch({runtime, frame});
    frame.span(kAtom_x)[0] = 2.25;
    frame.span(kAtom_fx)[0] = 0;
    frame.meta.get(kStress)[0] = 0;
    runtime.exec.trial_evaluation = true;
    axial.launch({runtime, frame});
    // Single Gaussian at 2, with z=1/2 and log epsilon=-5.
    const double force = 0.8 / (1 + std::exp(-4.875));
    EXPECT_DOUBLE_EQ(axial.last_cv(), 2.25);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], force, 1e-13);
    EXPECT_NEAR(frame.meta.get(kStress)[0], 2.25 * force, 1e-13);
}
} // namespace
