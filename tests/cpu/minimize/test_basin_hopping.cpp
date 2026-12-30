#include "atomiverse/cpu/minimize/basin_hopping.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/sd.h"
#include "cpu/driver/driver_test_helpers.h"
#include <gtest/gtest.h>

#include <numbers>

namespace ATV::cpu::minimizer
{
TEST(BasinHopping, ConstructorRejectsInvalidParameters)
{
    Minimize local;
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(BasinHopping(local, bad, 1, 0, 1), std::invalid_argument);
        EXPECT_THROW(BasinHopping(local, 1, bad, 0, 1), std::invalid_argument);
    }
    EXPECT_THROW(BasinHopping(local, 1, 1, 0, 0), std::invalid_argument);
}

TEST(BasinHopping, RunRejectsIncompleteSourcesBeforeInitialQuench)
{
    atv_test::StubProbeEnergy energy;
    atv_test::StubProbeForce force;
    Component* sources[] = {&energy, &force};
    for (auto* source : sources)
    {
        Minimize local;
        local.set_optimizer(SteepestDescent(0.01));
        local.set_evaluator_ref(*source);
        BasinHopping search(local, 1, 0.1, 42, 50);
        auto frame = atv_test::make_trivial_frame();
        try
        {
            search.run(frame, 0);
            ADD_FAILURE() << source->name() << " alone was accepted";
        }
        catch (const std::invalid_argument& error)
        {
            const auto* const missing = source == &energy ? "force" : "energy";
            EXPECT_NE(std::string(error.what()).find(missing), std::string::npos) << error.what();
        }
    }
}

TEST(BasinSnapshots, PromoteKeepsIndependentLowestSnapshot)
{
    internal::BasinSnapshots snapshots{Frame{1}};
    Frame trial(1);
    trial.span(kAtom_x)[0] = 3;
    trial.meta.get(kEnergy) = -1;
    snapshots.promote(std::move(trial), true);

    ASSERT_EQ(snapshots.current.span(kAtom_x)[0], 3);
    ASSERT_EQ(snapshots.current.meta.get(kEnergy), -1);
    snapshots.current.span(kAtom_x)[0] = 4;
    snapshots.current.meta.get(kEnergy) = 0;
    EXPECT_EQ(snapshots.best.span(kAtom_x)[0], 3);
    EXPECT_EQ(snapshots.best.meta.get(kEnergy), -1);
}

namespace
{
class BasinAcceptance : public ::testing::Test
{
  public:
    Frame frame{1};
    Context context{};
    ConvergenceMetrics metrics{};
    LoopState state{0, frame, context, metrics};
    internal::BasinAcceptance rule{1};
    void SetUp() override
    {
        rule.converged = true;
        frame.meta.get(kEnergy) = 0;
        rule.on_start(state);
    }
};
} // namespace

TEST_F(BasinAcceptance, OnStartRequiresSuccessfulQuench)
{
    rule.converged = false;
    EXPECT_THROW(rule.on_start(state), std::runtime_error);
}

TEST_F(BasinAcceptance, AfterStagesRejectsFailedQuenchEvenBelowMinimum)
{
    frame.meta.get(kEnergy) = -1;
    rule.converged = false;
    EXPECT_EQ(rule.after_stages(state), Outcome::Rollback);
    EXPECT_EQ(rule.probability, 0);
    EXPECT_EQ(rule.attempts, 1);
    EXPECT_EQ(rule.accepted, 0);
    EXPECT_EQ(rule.lowest, 0);
}

TEST_F(BasinAcceptance, AfterStagesRejectsUphillWithoutChangingCurrent)
{
    frame.meta.get(kEnergy) = std::numbers::ln2;
    rule.rng.seed(2);
    EXPECT_EQ(rule.after_stages(state), Outcome::Rollback);
    EXPECT_DOUBLE_EQ(rule.probability, 0.5);
    EXPECT_EQ(rule.energy, 0);
    EXPECT_FALSE(rule.last_accepted);
    EXPECT_FALSE(rule.improved);
}

TEST_F(BasinAcceptance, AfterStagesScoresFromAcceptedUphillMinimum)
{
    frame.meta.get(kEnergy) = std::numbers::ln2;
    rule.rng.seed(1);
    EXPECT_EQ(rule.after_stages(state), Outcome::Commit);
    EXPECT_EQ(rule.lowest, 0);
    EXPECT_EQ(rule.after_stages(state), Outcome::Commit);
    EXPECT_EQ(rule.probability, 1);
    EXPECT_EQ(rule.accepted, 2);
}

TEST_F(BasinAcceptance, AfterStagesOnlyFlagsStrictImprovement)
{
    frame.meta.get(kEnergy) = -1;
    ASSERT_EQ(rule.after_stages(state), Outcome::Commit);
    EXPECT_TRUE(rule.improved);
    EXPECT_EQ(rule.lowest, -1);
    ASSERT_EQ(rule.after_stages(state), Outcome::Commit);
    EXPECT_FALSE(rule.improved);
    EXPECT_EQ(rule.lowest, -1);
}
} // namespace ATV::cpu::minimizer
