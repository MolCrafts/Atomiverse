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
#include "atomiverse/cpu/evaluate/single_point.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/mndo.h"
#include "atomiverse/cpu/semiempirical/pm3.h"
#include "atomiverse/cpu/semiempirical/rm1.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/wrapped_molecule.h"

using namespace ATV;
using ATV::cpu::semiempirical::AM1;
using ATV::cpu::semiempirical::MNDO;
using ATV::cpu::semiempirical::PM3;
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

TEST(NddoMethod, CalcForcesOfAWrappedMoleculeEqualTheWholeOnes)
{
    const auto h2 = atv_test::semiempirical::make_h2();
    const auto check = [&](auto method) {
        method.set_convergence(1e-10, 1e-10);
        atv_test::expect_wrap_changes_nothing(h2, [&](cpu::Frame& f) { method.calc_forces(f); }, 1e-6);
        // The energy of a Frame that must not change, and the entry of a driver.
        const cpu::Frame whole = atv_test::at_cell_corner(h2);
        cpu::Frame moved = whole;
        cpu::md::wrap_owned(moved, moved.nlocal());
        const cpu::Frame& wrapped = moved;
        EXPECT_NEAR(method.calc_energy(wrapped).total_energy_ev, method.calc_energy(whole).total_energy_ev, 1e-6);
        atv_test::expect_wrap_changes_nothing(
            h2,
            [&](cpu::Frame& f) {
                cpu::Context ctx;
                ctx.exec.forces_requested = true;
                method.evaluate(cpu::LaunchContext{ctx, f, 0, 0, true});
            },
            1e-6);
    };
    check(AM1{});
    check(RM1{});
    check(MNDO{});
    check(PM3{});
}

TEST(NddoMethod, SinglePointCoversTheCurrentMoleculeForBorrowedMethods)
{
    // The one-shot helper owns the Evaluate pass. Its caller cannot set a list.
    const auto check = [](auto method) {
        auto frame = atv_test::semiempirical::make_h2();
        for (const double distance : {0.74, 0.92})
        {
            frame.span(kAtom_x)[1] = distance;
            ASSERT_NO_THROW(cpu::single_point(frame, method));
            ASSERT_TRUE(method.last_result().converged);
            EXPECT_NEAR(frame.meta.get(kEnergy), method.last_result().total_energy_ev, 1e-8);
        }
    };
    check(AM1{});
    check(RM1{});
    check(MNDO{});
    check(PM3{});
}

TEST(NddoMethod, RunNestedErasedRequiresCompleteMolecularRows)
{
    auto frame = atv_test::semiempirical::make_water();
    frame.box = {};
    cpu::Context missing;
    cpu::NeighborList<> short_list(1.1, 0.01); // Both O-H bonds, but no H-H row entry.
    cpu::FramePairs pairs(frame, short_list);
    const auto check = [&](auto method) {
        EXPECT_THROW(method.run_nested_erased(missing, frame, -1), std::runtime_error);
        EXPECT_THROW(method.run_nested_erased(pairs.context().runtime, frame, -1), std::runtime_error);
        EXPECT_FALSE(method.has_density());
    };
    check(AM1{});
    check(RM1{});
    check(MNDO{});
    check(PM3{});
}

TEST(NddoMethod, RunNestedErasedPreservesAcceptedDensityAcrossDisplacedTrials)
{
    auto frame = atv_test::semiempirical::make_water();
    frame.box = {};
    frame.span(kAtom_z)[2] = 0.1;
    cpu::NeighborList<> provider(2.0, 0.3);
    cpu::FramePairs rows(frame, provider);
    cpu::Runtime parent;
    parent.init();
    parent.set_frame(frame);
    auto& context = parent.context();
    context.md.full_pair_list = rows.context().runtime.md.full_pair_list;
    context.exec.forces_requested = true;
    AM1 method;
    method.set_convergence(1e-10, 1e-12);
    method.build_on(parent);
    method.run_nested_erased(context, frame, -1);
    ASSERT_TRUE(method.has_density());
    // OpenMOPAC 23.2.5, AM1 1SCF GRADIENTS XYZ AUX(PRECISION=9) PRECISE
    // SCFCRT=1.D-12 DISP, O(0,0,0) H(.96,0,0) H(-.24,.93,.1) [A].
    // b8e7e3a61c:tools/tb_oracle/inputs/mopac/live-23.2.5/pins.json.
    const auto check_water = [&] {
        const auto& result = method.last_result();
        EXPECT_NEAR(result.total_energy_ev, -348.56200724457074, 1e-6);
        EXPECT_NEAR(result.heat_of_formation_kcal_mol, -59.224043903444, 1e-6);
        ASSERT_EQ(result.mulliken_charges.size(), 3u);
        EXPECT_NEAR(result.mulliken_charges[0], -0.38533744728156, 1e-7);
        ASSERT_EQ(result.forces_ev_a.size(), 9u);
        EXPECT_NEAR(result.forces_ev_a[7], -0.1787451023674337, 1e-5);
    };
    check_water();
    context.exec.trial_evaluation = true;
    context.opt.line_search_trial = true;
    {
        EvaluationTransaction::Scope reject(parent.evaluation_transaction());
        frame.span(kAtom_x)[1] = 1.06;
        method.run_nested_erased(context, frame, -1);
        EXPECT_FALSE(parent.evaluation_transaction().empty());
    }
    // The row still names H2, but the H-H distance now exceeds the cutoff.
    frame.span(kAtom_x)[1] = 1.6;
    EXPECT_THROW(method.run_nested_erased(context, frame, -1), std::runtime_error);
    EXPECT_FALSE(method.last_result().converged);
    ASSERT_TRUE(method.has_density());
    frame.span(kAtom_x)[1] = 0.96;
    context.exec.trial_evaluation = false;
    context.opt.line_search_trial = false;
    // Only the accepted density can recover in the minimum two iterations.
    EXPECT_EQ(method.run_nested_erased(context, frame, 2), 2);
    check_water();
    method.destroy_on(parent);
}
