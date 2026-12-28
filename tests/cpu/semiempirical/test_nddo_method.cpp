/// @file tests/cpu/semiempirical/test_nddo_method.cpp
/// @brief Unit tests of `cpu::semiempirical::NddoMethod`
///        (cpu/semiempirical/nddo_method.h), the shared driver of AM1 / RM1:
///        which evaluations keep their density as the next guess, the move
///        constructor (persistent stage addresses, refusal while mounted), and
///        the nested budget.

#include <stdexcept>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/rm1.h"

using namespace ATV;
using ATV::cpu::semiempirical::AM1;
using ATV::cpu::semiempirical::RM1;

/// The minimizer may skip the committed replay of an accepted line-search trial
/// only if the trial already kept its density; Monte Carlo trials and the
/// initial force preparation keep nothing.
TEST(NddoMethod, EvaluateKeepsDensityOfLineSearchTrialsOnly)
{
    EXPECT_TRUE(AM1{}.trial_invariant());
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_z)[1] = 0.74;
    frame.box = cpu::Box::cubic(20.0);
    struct Case
    {
        bool initializing, trial, line_search, keeps;
    };
    for (const auto& [initializing, trial, line_search, keeps] :
         {Case{false, false, false, true}, Case{false, true, true, true}, Case{false, true, false, false},
          Case{true, false, false, false}})
    {
        SCOPED_TRACE(testing::Message() << initializing << trial << line_search);
        cpu::Context ctx;
        ctx.exec.initializing_forces = initializing;
        ctx.exec.trial_evaluation = trial;
        ctx.opt.line_search_trial = line_search;
        AM1 method;
        method.evaluate(cpu::LaunchContext{ctx, frame, 0, 0});
        EXPECT_EQ(method.has_density(), keeps);
    }
}

TEST(NddoMethod, MoveConstructorKeepsPersistentStageAndCriterionAddresses)
{
    const auto check = []<typename Method> {
        Method original;
        ASSERT_EQ(original.plan().slots.size(), 4u);
        ASSERT_EQ(original.plan().lifecycle_only.size(), 1u);
        auto* stage = original.plan().slots[0].ops[0].component;
        auto* criterion = original.plan().lifecycle_only[0];
        Method moved(std::move(original));
        EXPECT_EQ(moved.plan().slots[0].ops[0].component, stage);
        EXPECT_EQ(moved.plan().lifecycle_only[0], criterion);
        moved.reset_history();
        EXPECT_EQ(moved.plan().slots[0].ops[0].component, stage);
        EXPECT_EQ(moved.plan().lifecycle_only[0], criterion);
    };
    check.operator()<AM1>();
    check.operator()<RM1>();
}

TEST(NddoMethod, MoveConstructorRejectsMountedMethodWithoutReleasingLifecycle)
{
    const auto check = []<typename Method> {
        struct Probe : ATV::cpu::Component
        {
            int builds = 0, destroys = 0;
            [[nodiscard]] std::string name() const override { return "nddo_lifecycle_probe"; }
            void build(const ATV::cpu::BuildContext& /*ctx*/) override { ++builds; }
            void launch(const ATV::cpu::LaunchContext& /*ctx*/) override {}
            void destroy(const ATV::cpu::DestroyContext& /*ctx*/) override { ++destroys; }
        } probe;
        ATV::cpu::Frame frame(1);
        ATV::cpu::Runtime runtime;
        Method method;
        method.on(ATV::nddo::Phase::check).add_ref(probe);
        runtime.init();
        runtime.load(method.plan());
        runtime.set_frame(frame);
        method.build_on(runtime);
        EXPECT_EQ(probe.builds, 1);
        EXPECT_EQ(probe.destroys, 0);
        EXPECT_THROW({ Method moved(std::move(method)); }, std::logic_error);
        // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move): the refused move left the method as it was
        EXPECT_NE(method.execution_plan(), nullptr);
        EXPECT_EQ(probe.destroys, 0);
        method.destroy_on(runtime);
        EXPECT_EQ(probe.destroys, 1);
        EXPECT_EQ(method.execution_plan(), nullptr);
        method.build_on(runtime);
        EXPECT_EQ(probe.builds, 2);
        method.destroy_on(runtime);
        EXPECT_EQ(probe.destroys, 2);
    };
    check.operator()<AM1>();
    check.operator()<RM1>();
}

TEST(NddoMethod, DefaultBudgetIsUnbounded)
{
    cpu::semiempirical::RM1 method{/*charge=*/1, /*multiplicity=*/1};
    EXPECT_EQ(method.default_budget(), -1);
}
