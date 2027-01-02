/// @file tests/cpu/semiempirical/test_nddo_method.cpp
/// @brief Unit tests of `cpu::semiempirical::NddoMethod`
///        (cpu/semiempirical/nddo_method.h), the shared NDDO driver:
///        which evaluations keep their density as the next guess, the move
///        constructor (persistent stage addresses, refusal while mounted), and
///        the nested budget.

#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/mndo.h"
#include "atomiverse/cpu/semiempirical/pm3.h"
#include "atomiverse/cpu/semiempirical/rm1.h"
#include "atomiverse/cpu/units/frame.h"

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

// AmberTools 26.0 SQM 19, sqm -O -i sqm.in -o sqm.out. Singlet, qm_theory and
// qmcharge below, maxcyc=0, tight_p_conv=1, scfconv=1.d-10, itrmax=1000,
// verbosity=4, printcharges=1. Total SCF energy and heat of formation in eV,
// Mulliken charges printed to 0.001 e. "Forces on QM atoms" are gradients:
// negate and divide by 23.061 kcal/mol per eV for forces in eV/Angstrom.
TEST(NddoMethod, CalcForcesMatchesSqmForAmmoniumAndMethanoate)
{
    struct Site
    {
        int number;
        double x, y, z;
    };
    const std::vector<Site> ammonium{
        {7, 0, 0, 0}, {1, .62, .60, .56}, {1, -.59, -.61, .63}, {1, -.62, .54, -.59}, {1, .55, -.58, -.61}};
    const std::vector<Site> methanoate{{6, 0, 0, 0}, {8, 1.22, .08, .03}, {8, -.61, 1.12, -.04}, {1, -.58, -.94, .08}};
    const auto check = [](auto method, const std::vector<Site>& sites, double energy, double heat,
                          const std::vector<double>& charges, const std::vector<double>& forces) {
        SCOPED_TRACE(testing::Message() << method.name() << " charge " << method.charge());
        cpu::Frame frame(static_cast<LocalInt>(sites.size()));
        units::annotate(frame, "metal");
        frame.box = cpu::Box::cubic(30.);
        for (std::size_t i = 0; i < sites.size(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = sites[i].number;
            frame.span(kAtom_x)[i] = sites[i].x;
            frame.span(kAtom_y)[i] = sites[i].y;
            frame.span(kAtom_z)[i] = sites[i].z;
        }
        method.set_convergence(1e-10, 1e-11);
        const auto& result = method.calc_forces(frame);
        ASSERT_TRUE(result.converged);
        EXPECT_NEAR(result.total_energy_ev, energy, 0.001);
        EXPECT_NEAR(method.last_heat_of_formation(), heat, 0.001);
        const auto& q = result.mulliken_charges;
        ASSERT_EQ(q.size(), sites.size());
        ASSERT_EQ(q.size(), charges.size());
        EXPECT_NEAR(std::accumulate(q.begin(), q.end(), 0.0), method.charge(), 1e-8);
        for (std::size_t i = 0; i < q.size(); ++i)
            EXPECT_NEAR(q[i], charges[i], 0.0006) << "atom " << i;
        ASSERT_EQ(result.forces_ev_a.size(), 3 * sites.size());
        ASSERT_EQ(result.forces_ev_a.size(), forces.size());
        for (std::size_t i = 0; i < forces.size(); ++i)
            EXPECT_NEAR(result.forces_ev_a[i], forces[i], 0.002) << "atom " << i / 3 << " axis " << i % 3;
    };
    check(MNDO{+1}, ammonium, -256.94719502, 7.18140672, {0.061, 0.242, 0.246, 0.227, 0.223},
          {-0.7969230085, -0.6667069165, 1.0926088520, -0.2719669478, -0.0634738813, -0.1267944294, 0.7928769539,
           0.7310227584, -0.6261648955, -0.2674674520, 0.5430477658, -0.0593813740, 0.5434804544, -0.5438897264,
           -0.2802681532});
    check(MNDO{-1}, methanoate, -787.08766869, -4.10877188, {0.342, -0.602, -0.663, -0.077},
          {-3.1892000774, 2.8695713330, 0.2894128966, 4.8596445990, -1.5847551743, 0.0118329464, -1.5194468001,
           -0.5712317054, -0.1776203261, -0.1509977214, -0.7135844533, -0.1236255169});
    check(PM3{+1}, ammonium, -217.07838005, 6.76597619, {0.929, 0.023, 0.027, 0.012, 0.009},
          {-0.6759474750, -0.5709585282, 0.8825519364, -1.0236390625, -0.7917879867, -0.7596330723, 1.3844303558,
           1.3477546170, -1.2529867557, 0.4374406932, -0.1079446737, 0.6618548969, -0.1222845114, 0.1229365717,
           0.4682129948});
    check(PM3{-1}, methanoate, -722.48934262, -4.6666888, {0.388, -0.638, -0.701, -0.049},
          {-2.5970117920, 2.2195279192, 0.2663455833, 2.8416905024, -0.9243778358, -0.0252289786, -0.3879568744,
           -1.1565325463, -0.1054323896, 0.1432781639, -0.1386175371, -0.1356842151});
}
