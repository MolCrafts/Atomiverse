#include "atomiverse/cpu/minimize/minima_hopping.h"
#include <gtest/gtest.h>

namespace ATV::cpu::minimizer
{
namespace
{
class HoppingPolicy : public ::testing::Test
{
  public:
    Frame frame{3};
    Context context{};
    ConvergenceMetrics metrics{};
    LoopState state{0, frame, context, metrics};
    internal::HoppingPolicy policy{2, 1, 2, 3, .5, .5, 2, 1e-8, 1e-5};
    void SetUp() override
    {
        policy.converged = policy.escaped = true;
        frame.meta.get(kEnergy) = 0;
        frame.span(kAtom_x)[1] = 1;
        frame.span(kAtom_y)[2] = 2;
        policy.on_start(state);
    }
};
} // namespace
TEST_F(HoppingPolicy, AfterStagesRejectsEqualityThenAcceptsRediscovery)
{
    frame.meta.get(kEnergy) = 1;
    frame.span(kAtom_x)[1] = 2;
    ASSERT_EQ(policy.after_stages(state), Outcome::Rollback);
    EXPECT_EQ(policy.k, 1);
    EXPECT_EQ(policy.d, 2);
    EXPECT_EQ(policy.history.size(), 1);
    ASSERT_EQ(policy.after_stages(state), Outcome::Commit);
    EXPECT_EQ(policy.d, 1);
    EXPECT_EQ(policy.k, .5);
    EXPECT_EQ(policy.best, 0);
    EXPECT_EQ(policy.current, 1);
    EXPECT_EQ(policy.accepted, 1);
}
TEST_F(HoppingPolicy, AfterStagesSeparatesEqualEnergyShapesAndPriorVisits)
{
    frame.span(kAtom_x)[1] = 2;
    ASSERT_EQ(policy.after_stages(state), Outcome::Commit);
    frame.span(kAtom_x)[1] = 1;
    EXPECT_EQ(policy.after_stages(state), Outcome::Rollback);
    EXPECT_STREQ(policy.result, "revisited");
    EXPECT_EQ(policy.k, 3);
    EXPECT_EQ(policy.d, .5);
}
TEST_F(HoppingPolicy, AfterStagesRecognizesRotatedTranslatedReturn)
{
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    x[0] = x[1] = 3;
    x[2] = 1;
    y[1] = 1;
    y[2] = 0;
    EXPECT_EQ(policy.after_stages(state), Outcome::Rollback);
    EXPECT_STREQ(policy.result, "returned");
    EXPECT_EQ(policy.k, 4);
    EXPECT_EQ(policy.d, 1);
}
TEST_F(HoppingPolicy, AfterStagesRollsBackFailuresWithoutAdaptation)
{
    policy.escaped = false;
    EXPECT_EQ(policy.after_stages(state), Outcome::Rollback);
    EXPECT_STREQ(policy.result, "md_exhausted");
    policy.escaped = true;
    policy.converged = false;
    frame.meta.get(kEnergy) = -1;
    EXPECT_EQ(policy.after_stages(state), Outcome::Rollback);
    EXPECT_STREQ(policy.result, "quench_failed");
    EXPECT_EQ(policy.attempts, 2);
    EXPECT_EQ(policy.history.size(), 1);
    EXPECT_EQ(policy.k, 2);
    EXPECT_EQ(policy.d, 1);
    policy.converged = true;
    EXPECT_EQ(policy.after_stages(state), Outcome::Commit);
    EXPECT_EQ(policy.best, -1);
}
TEST_F(HoppingPolicy, OnStartClearsHistoryAndRestoresParameters)
{
    frame.meta.get(kEnergy) = -1;
    ASSERT_EQ(policy.after_stages(state), Outcome::Commit);
    policy.on_start(state);
    EXPECT_EQ(policy.history.size(), 1);
    EXPECT_EQ(policy.attempts, 0);
    EXPECT_EQ(policy.k, 2);
    EXPECT_EQ(policy.d, 1);
}
} // namespace ATV::cpu::minimizer
