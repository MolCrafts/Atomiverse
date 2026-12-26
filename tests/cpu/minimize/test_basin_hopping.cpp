#include "atomiverse/cpu/minimize/basin_hopping.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include <gtest/gtest.h>

namespace ATV::cpu::minimizer {
TEST(BasinHopping, ConstructorRejectsInvalidParameters) {
    Minimize local;
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        EXPECT_THROW(BasinHopping(local, bad, 1, 0, 1), std::invalid_argument);
        EXPECT_THROW(BasinHopping(local, 1, bad, 0, 1), std::invalid_argument);
    }
    EXPECT_THROW(BasinHopping(local, 1, 1, 0, 0), std::invalid_argument);
}

class BasinAcceptance : public ::testing::Test {
  protected:
    Frame frame{1};
    Context context{};
    ConvergenceMetrics metrics{};
    LoopState state{0, frame, context, metrics};
    internal::BasinAcceptance rule{1};
    void SetUp() override {
        rule.converged = true;
        frame.meta.get(kEnergy) = 0;
        rule.on_start(state);
    }
};

TEST_F(BasinAcceptance, OnStartRequiresSuccessfulQuench) {
    rule.converged = false;
    EXPECT_THROW(rule.on_start(state), std::runtime_error);
}

TEST_F(BasinAcceptance, AfterStagesRejectsFailedQuenchEvenBelowMinimum) {
    frame.meta.get(kEnergy) = -1;
    rule.converged = false;
    EXPECT_EQ(rule.after_stages(state), Outcome::Rollback);
    EXPECT_EQ(rule.probability, 0);
    EXPECT_EQ(rule.attempts, 1);
    EXPECT_EQ(rule.accepted, 0);
    EXPECT_EQ(rule.lowest, 0);
}

TEST_F(BasinAcceptance, AfterStagesRejectsUphillWithoutChangingCurrent) {
    frame.meta.get(kEnergy) = std::log(2.);
    rule.rng.seed(2);
    EXPECT_EQ(rule.after_stages(state), Outcome::Rollback);
    EXPECT_DOUBLE_EQ(rule.probability, 0.5);
    EXPECT_EQ(rule.energy, 0);
    EXPECT_FALSE(rule.last_accepted);
}

TEST_F(BasinAcceptance, AfterStagesScoresFromAcceptedUphillMinimum) {
    frame.meta.get(kEnergy) = std::log(2.);
    rule.rng.seed(1);
    EXPECT_EQ(rule.after_stages(state), Outcome::Commit);
    EXPECT_EQ(rule.lowest, 0);
    EXPECT_EQ(rule.after_stages(state), Outcome::Commit);
    EXPECT_EQ(rule.probability, 1);
    EXPECT_EQ(rule.accepted, 2);
}

TEST_F(BasinAcceptance, PromoteKeepsIndependentLowestSnapshot) {
    Frame current(frame), best(frame);
    frame.meta.get(kEnergy) = -1;
    frame.span(kAtom_x)[0] = 3;
    ASSERT_EQ(rule.after_stages(state), Outcome::Commit);
    rule.promote(current, std::move(frame), best);
    current.span(kAtom_x)[0] = 4;
    EXPECT_EQ(best.span(kAtom_x)[0], 3);
    EXPECT_EQ(best.meta.get(kEnergy), -1);
}
} // namespace ATV::cpu::minimizer
