/// @file tests/cpu/minimize/test_minimize.cpp
/// @brief Unit tests of `cpu::minimizer::Minimize` (cpu/minimize/minimize.h):
///        the optimizer setter, the defaults and build-time checks of the
///        preset (`install_defaults`, `build`), the stopping rule and
///        iteration budget of `run()`, the force replay it publishes for
///        line-search trials, the evaluation transaction around an iteration,
///        and the output step convention of the loop.
///
/// Force replay. `Minimize` publishes `reeval_forces` (`minimize.h`), and
/// StrongWolfe — the DEFAULT mode for LBFGS and CG — calls it once per trial
/// geometry to read phi(alpha) and phi'(alpha) back off the Frame. The replay
/// walks the force slot: Zero* → evaluator → reduce (`Runtime::run_stage` →
/// `Runtime::run_slot_`). A nested method node (`Driver<scf::Phase>` + the
/// pure `HF` kind tag, the shape `cpu::scf::RHF` presents) sits in that slot
/// as a driver op. If `run_slot_` skipped it, each trial would see the zeroed
/// frame, E = 0 and f = 0. The witness is a call counter on the node: it is
/// entered once per iteration (from `Runtime::step`) PLUS once per trial. The
/// physics is a closed-form harmonic well, so no SCF runs.
///
/// Output convention: see `minimize_output_helpers.h`.

#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/evaluation_history.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/line_search.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/projected_gradient.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/record/thermo.h"

#include "cpu/driver/driver_test_helpers.h"
#include "cpu/minimize/minimize_output_helpers.h"
#include "cpu/minimize/optimizer_test_helpers.h"

using namespace ATV;

using atv_test::make_trivial_frame;
using atv_test::StubEnergyEvaluator;
using atv_test::StubForceEvaluator;
using atv_test::StubOptimizer;

namespace mo = atv_test::minimize_output;

namespace
{

// ── Stopping rule ─────────────────────────────────────────────────────────

/// Publishes a force that collapses to zero on the iteration whose 0-based
/// step index equals `converge_at_step`. Uses `LaunchContext::step` so the
/// trigger lines up with the driver's iteration counter.
struct ConvergeAtStep : ATV::cpu::Component
{
    int converge_at_step;
    int launch_count = 0;
    explicit ConvergeAtStep(int s) : converge_at_step(s) {}
    [[nodiscard]] std::string name() const override { return "converge_at_step"; }
    [[nodiscard]] ATV::Role role() const override
    {
        return 0; // LoopControl-like metrics publisher
    }
    void launch(const ATV::cpu::LaunchContext& ctx) override
    {
        ++launch_count;
        // A component does not declare convergence — it publishes what it
        // measured. Here: pretend the force collapses to zero once the target
        // step is reached, and let a ForceConverged criterion draw the
        // conclusion.
        if (ATV::ConvergenceMetrics* m = ctx.runtime.loop.metrics)
        {
            const bool done = ctx.step >= converge_at_step;
            m->max_force = done ? 0.0 : 1.0;
            m->rms_force = done ? 0.0 : 1.0;
            m->max_displacement = 0.0;
            m->rms_displacement = 0.0;
            m->energy_change = 0.0;
            m->has_displacement = true;
        }
    }
};

// ── Nested force source ───────────────────────────────────────────────────

/// Anisotropic spring constants [eV/Å²]. Spread so the 6-dimensional
/// quadratic is not solved by one exact step and the loop keeps line-searching.
constexpr double kSpring[3] = {1.0, 2.5, 4.0};

/// Well centres [Å], one per atom.
constexpr double kCentre[2][3] = {{0.0, 0.0, 0.0}, {1.2, 0.0, 0.0}};

/// @brief A nested method node with closed-form physics.
///
/// Node shape only — `Driver<scf::Phase>` + `cpu::HF`, never a `Component` —
/// so `Minimize::validate_components` credits it as the force source and the
/// Plan holds it as a driver op. `run_nested_erased` is the single entry point
/// for BOTH dispatch paths (`Runtime::step` and `Runtime::run_slot_`), so
/// `calls` counts force evaluations exactly.
///
/// Energy [eV] and force [eV/Å] of an anisotropic harmonic well:
///   E = ½ Σ_i Σ_d k_d (r_id − c_id)²,   f_id = −k_d (r_id − c_id).
class HarmonicMethodNode : public cpu::Driver<ATV::scf::Phase>, public cpu::HF, public EvaluationHistory
{
  public:
    int calls = 0, trials = 0, commits = 0, discards = 0;
    double accepted_energy = 123.0, candidate_energy = 0.0;
    bool pending = false;
    void commit_evaluation() noexcept override
    {
        if (pending)
        {
            accepted_energy = candidate_energy;
            ++commits;
        }
        pending = false;
    }
    void discard_evaluation() noexcept override
    {
        ++discards;
        pending = false;
    }

    BigInt run_nested_erased(cpu::Context& context, cpu::Frame& f, BigInt /*budget*/) final
    {
        ++calls;
        // Park the resolution window like a real method node does
        // (`MeanFieldMethod::calc_energy`): a driver op is dispatched OUTSIDE the
        // per-component window, and a line-search trial re-enters it from
        // inside the optimizer's own window.
        const auto saved = f.resolution_window();
        const int n = f.nlocal();
        StorageReal* x = f.span(kAtom_x);
        StorageReal* y = f.span(kAtom_y);
        StorageReal* z = f.span(kAtom_z);
        AccReal* fx = f.span(kAtom_fx);
        AccReal* fy = f.span(kAtom_fy);
        AccReal* fz = f.span(kAtom_fz);
        double e = 0;
        for (int i = 0; i < n && i < 2; ++i)
        {
            const double dx = static_cast<double>(x[i]) - kCentre[i][0];
            const double dy = static_cast<double>(y[i]) - kCentre[i][1];
            const double dz = static_cast<double>(z[i]) - kCentre[i][2];
            e += 0.5 * (kSpring[0] * dx * dx + kSpring[1] * dy * dy + kSpring[2] * dz * dz);
            // ZeroForces ran first in this slot (Minimize binds it at -1000),
            // on the replay path as well — assignment is the whole force.
            fx[i] = -kSpring[0] * dx;
            fy[i] = -kSpring[1] * dy;
            fz[i] = -kSpring[2] * dz;
        }
        f.meta.get(kEnergy) = e;
        if (context.exec.trial_evaluation)
            ++trials;
        if (!context.exec.initializing_forces && !context.exec.trial_evaluation)
        {
            context.exec.evaluation_transaction->enlist(*this);
            candidate_energy = e;
            pending = true;
        }
        f.restore_resolution_window(saved);
        return 1;
    }

  protected:
    void validate_components() const override {}
};

/// @brief Two atoms displaced off their well centres.
cpu::Frame displaced_pair()
{
    cpu::Frame f(2);
    const double x0[2][3] = {{0.40, 0.30, -0.20}, {1.65, -0.25, 0.35}};
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = x0[i][0];
        f.span(kAtom_y)[i] = x0[i][1];
        f.span(kAtom_z)[i] = x0[i][2];
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_atomic_number)[i] = 1;
    }
    f.box = cpu::Box::cubic(20.0);
    return f;
}

/// Tolerances far below anything this well reaches in four iterations, so the
/// loop always spends its full budget and the iteration count is a fixed
/// reference for the call count.
cpu::ForceConverged never_converges() { return cpu::ForceConverged{1e-12, 1e-12, 1e-12, 1e-12, 1e-14}; }

struct NestedRun
{
    int iterations; ///< Iterations `run()` reports.
    int calls;      ///< Entries into the nested node.
};

/// @brief `max_iter` iterations of `optimizer` on the displaced pair with
///        the nested node as the only force source.
NestedRun run_on_nested_node(cpu::minimizer::LBFGS optimizer, int max_iter)
{
    cpu::Frame frame = displaced_pair();
    HarmonicMethodNode method;
    cpu::minimizer::Minimize opt;
    opt.set_optimizer(std::move(optimizer));
    opt.on(ATV::minimizer::Phase::force).add_ref(method, /*order=*/0, /*budget=*/1);
    opt.add_criterion(never_converges());
    opt.build();
    const auto iterations = static_cast<int>(opt.run(frame, max_iter));
    return {iterations, method.calls};
}

/// A component that fails a line-search trial (by an infinite energy or by
/// throwing), or throws after the committed force evaluation.
struct TrialFailure final : cpu::Component
{
    enum class Mode
    {
        Reject,
        Throw,
        AfterForce
    } mode;
    explicit TrialFailure(Mode value) : mode(value) {}
    [[nodiscard]] std::string name() const override { return "trial_failure"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        if (ctx.runtime.exec.initializing_forces)
            return;
        if (ctx.runtime.exec.trial_evaluation)
        {
            if (mode == Mode::Throw)
                throw std::runtime_error("injected trial failure");
            if (mode == Mode::Reject)
                ctx.frame.meta.get(kEnergy) = std::numeric_limits<double>::infinity();
        }
        else if (mode == Mode::AfterForce)
        {
            throw std::runtime_error("injected later component failure");
        }
    }
};

// ── Defaults ──────────────────────────────────────────────────────────────

/// Exposes the protected default installation and criterion poll.
class DefaultsMinimize : public cpu::minimizer::Minimize
{
  public:
    using cpu::minimizer::Minimize::install_defaults;
    using cpu::minimizer::Minimize::metrics;
    using cpu::minimizer::Minimize::poll_criteria_;
    std::size_t criterion_count() const { return criteria_.size(); }
};

/// @brief Component-name sequence of one compiled Plan phase slot.
std::vector<std::string> slot_names(const Plan<cpu::Component>& plan, std::size_t phase)
{
    std::vector<std::string> names;
    for (const auto& op : plan.slots[phase].ops)
        names.push_back(op.component->name());
    return names;
}

} // namespace

// ── set_optimizer ─────────────────────────────────────────────────────────

TEST(Minimize, SetOptimizerAcceptsSameTypeTwice)
{
    cpu::minimizer::Minimize opt;
    EXPECT_NO_THROW(opt.set_optimizer(cpu::minimizer::LBFGS{}));
    EXPECT_NO_THROW(opt.set_optimizer(cpu::minimizer::LBFGS{}));
}

TEST(Minimize, SetOptimizerRefInvalidatesDefaultAndKeepsExplicitCriteria)
{
    cpu::minimizer::AnisotropicCellRelax scalar;
    cpu::minimizer::AnisotropicCellRelax selected{cpu::StressTarget::Diagonal{0, std::nullopt, std::nullopt}};
    cpu::ForceConverged force;
    cpu::minimizer::Minimize opt;
    opt.on(ATV::minimizer::Phase::force).add(StubForceEvaluator{});
    opt.set_optimizer_ref(scalar);
    opt.build();
    opt.add_criterion_ref(force);
    opt.build();
    const auto& criteria = opt.plan().lifecycle_only;
    ASSERT_EQ(criteria.size(), 1u);
    EXPECT_EQ(criteria.front(), &force);

    opt.set_optimizer_ref(selected);
    EXPECT_FALSE(opt.is_built());
    opt.build();
    ASSERT_EQ(criteria.size(), 2u);
    EXPECT_EQ(criteria.front(), &force);
    EXPECT_EQ(criteria.back()->name(), "stress_converged");

    opt.set_optimizer_ref(scalar);
    opt.build();
    ASSERT_EQ(criteria.size(), 1u);
    EXPECT_EQ(criteria.front(), &force);
}

TEST(Minimize, SetOptimizerRejectsDifferentTypeAfterFirst)
{
    cpu::minimizer::Minimize opt;
    opt.set_optimizer(cpu::minimizer::LBFGS{});
    EXPECT_THROW(opt.set_optimizer(cpu::minimizer::CG{}), std::invalid_argument);
}

TEST(Minimize, UnfixAllowsOptimizerReplacement)
{
    cpu::minimizer::Minimize opt;
    opt.set_evaluator(cpu::PairLJCut{mo::kEps, mo::kSigma, mo::kCutoff});
    opt.set_neighbor(cpu::NeighborList<>{mo::kCutoff, mo::kSkin});
    opt.set_optimizer(cpu::minimizer::LBFGS{});
    opt.build();
    // Removing the only optimizer reports an incomplete plan, but removes it.
    EXPECT_THROW(opt.unfix("lbfgs"), std::runtime_error);
    EXPECT_NO_THROW(opt.set_optimizer(cpu::minimizer::CG{}));
    EXPECT_NO_THROW(opt.build());
}

// The stub leaves zero virial. Mean pressure is on target, but xy misses by 0.005.
TEST(Minimize, UnfixRestoresRequiredShearCheckAlongsidePressure)
{
    cpu::minimizer::Minimize opt;
    opt.set_units("lj");
    opt.set_optimizer(
        cpu::minimizer::TriclinicCellRelax{cpu::StressTarget(cpu::StressTarget::Components{0, 0, 0, 0.005, 0, 0})});
    opt.on(minimizer::Phase::force).add(StubForceEvaluator{});
    opt.add_criterion(cpu::PressureConverged{0, 1e-8});
    opt.build();
    opt.unfix("stress_converged");

    auto frame = make_trivial_frame();
    opt.run(frame, 1);
    EXPECT_FALSE(opt.converged());
    const auto& criteria = opt.plan().lifecycle_only;
    ASSERT_EQ(criteria.size(), 2u);
    EXPECT_EQ(criteria.front()->name(), "pressure_converged");
    EXPECT_EQ(criteria.back()->name(), "stress_converged");
}

// Zero virial misses the selected z pressure by 5e-5, above the borrowed tolerance.
TEST(Minimize, UnfixResolvesBorrowedStressTargetBeforeFirstBuild)
{
    cpu::StressConverged criterion{std::nullopt, 1e-8};
    cpu::minimizer::Minimize opt;
    opt.set_units("lj");
    opt.set_optimizer(cpu::minimizer::AnisotropicCellRelax{cpu::StressTarget::Diagonal{0, std::nullopt, -5e-5}});
    opt.on(minimizer::Phase::force).add(StubForceEvaluator{});
    opt.add_criterion(cpu::PressureConverged{0, 1e-8});
    opt.add_criterion_ref(criterion);
    opt.unfix("pressure_converged");

    auto frame = make_trivial_frame();
    opt.run(frame, 1);
    EXPECT_FALSE(opt.converged());
    ASSERT_EQ(opt.plan().lifecycle_only.size(), 1u);
    EXPECT_EQ(opt.plan().lifecycle_only.front(), &criterion);
}

// ── build (install_defaults) ──────────────────────────────────────────────

TEST(Minimize, BuildAcceptsPairPotentialWithNeighborList)
{
    cpu::minimizer::Minimize opt;
    opt.set_evaluator(cpu::PairLJCut{mo::kEps, mo::kSigma, mo::kCutoff});
    opt.set_neighbor(cpu::NeighborList<>{mo::kCutoff, mo::kSkin});
    opt.set_optimizer(cpu::minimizer::LBFGS{});
    EXPECT_NO_THROW(opt.build());
}

TEST(Minimize, BuildRejectsPairPotentialWithoutNeighborList)
{
    cpu::minimizer::Minimize opt;
    opt.set_evaluator(cpu::PairLJCut{mo::kEps, mo::kSigma, mo::kCutoff});
    opt.set_optimizer(cpu::minimizer::LBFGS{});
    try
    {
        opt.build();
        FAIL() << "expected throw — Minimize pair without set_neighbor";
    }
    catch (const std::runtime_error& e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("neighbor"), std::string::npos) << msg;
        EXPECT_NE(msg.find("lj"), std::string::npos) << msg;
    }
}

/// The per-phase component sequence of the default Plan: the optimizer on
/// its three phases, the zeroing defaults and `reduce` around the force
/// source, and nothing on end_of_step.
TEST(Minimize, BuildCompilesDefaultPlanShape)
{
    cpu::minimizer::Minimize opt;
    opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.01, 10});
    StubForceEvaluator force;
    opt.on(ATV::minimizer::Phase::force).add_ref(force);
    opt.build();

    const auto& plan = opt.plan();
    ASSERT_EQ(plan.slots.size(), static_cast<std::size_t>(ATV::minimizer::Phase::COUNT));
    using P = ATV::minimizer::Phase;
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::search_direction)), (std::vector<std::string>{"lbfgs"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::line_search)), (std::vector<std::string>{"lbfgs"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::force)),
              (std::vector<std::string>{"zero_forces", "zero_energy", "zero_stress", "stub_force", "reduce"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::convergence_check)), (std::vector<std::string>{"lbfgs"}));
    // No `publish` default: asynchronous observers read the driver's shared
    // capture buffer, so end_of_step carries only what the user binds.
    EXPECT_TRUE(slot_names(plan, static_cast<std::size_t>(P::end_of_step)).empty());
}

/// With only stop guards registered, the `ForceConverged` default is added
/// once (idempotent over two calls) and judges the published max force.
TEST(Minimize, InstallDefaultsAddsForceConvergedWhenOnlyGuardsExist)
{
    DefaultsMinimize driver;
    driver.add_criterion(cpu::StopOnNaN{});
    driver.install_defaults();
    driver.install_defaults();
    ASSERT_TRUE(driver.has_convergence_criterion());
    EXPECT_EQ(driver.criterion_count(), 2u);
    cpu::Frame frame(1);
    cpu::Context context;
    driver.metrics().max_force = 1;
    EXPECT_EQ(driver.poll_criteria_(0, frame, context), Verdict::Continue);
    driver.metrics().max_force = 0;
    EXPECT_EQ(driver.poll_criteria_(1, frame, context), Verdict::Converged);
}

TEST(Minimize, InstallDefaultsAddsStressOnceAlongsideAtomicRequirements)
{
    DefaultsMinimize driver;
    driver.add_criterion(cpu::ForceConverged{});
    driver.set_optimizer(cpu::minimizer::TriclinicCellRelax{});
    driver.install_defaults();
    driver.install_defaults();
    ASSERT_EQ(driver.criterion_count(), 2u);
    cpu::Frame frame(1);
    cpu::Context ctx;
    frame.box = cpu::Box::cubic(2);
    frame.meta.get(kStress)[4] = 8;
    EXPECT_EQ(driver.poll_criteria_(0, frame, ctx), Verdict::Continue);
    frame.meta.get(kStress)[4] = 0;
    EXPECT_EQ(driver.poll_criteria_(1, frame, ctx), Verdict::Converged);
}

/// An explicit convergence criterion suppresses the `ForceConverged` default.
TEST(Minimize, InstallDefaultsKeepsExplicitConvergenceCriterion)
{
    DefaultsMinimize driver;
    driver.add_criterion(cpu::PressureConverged{});
    driver.install_defaults();
    EXPECT_EQ(driver.criterion_count(), 1u);
}

// ── run: budget and stopping rule ─────────────────────────────────────────

// The stub leaves the virial at zero, so the pressure error is exactly
// minus the applied target on each selected component.
TEST(Minimize, RunKeepsBorrowedStressCriterionLocalToEachDriver)
{
    cpu::StressConverged criterion{std::nullopt, 1e-8};
    cpu::minimizer::Minimize shear;
    shear.set_optimizer(
        cpu::minimizer::TriclinicCellRelax{cpu::StressTarget(cpu::StressTarget::Components{0, 0, 0, 5e-5, 0, 0})});
    shear.on(minimizer::Phase::force).add(StubForceEvaluator{});
    shear.add_criterion_ref(criterion);
    shear.build();

    cpu::minimizer::Minimize normal;
    normal.set_optimizer(cpu::minimizer::AnisotropicCellRelax{cpu::StressTarget::Diagonal{0, std::nullopt, 0}});
    normal.on(minimizer::Phase::force).add(StubForceEvaluator{});
    normal.add_criterion_ref(criterion);
    normal.build();

    auto frame = make_trivial_frame();
    shear.run(frame, 1);
    EXPECT_FALSE(shear.converged());
    auto other = make_trivial_frame();
    normal.run(other, 1);
    EXPECT_TRUE(normal.converged());
}

TEST(Minimize, RunReplacesAutomaticStressCheckAfterLateRegistration)
{
    for (bool borrow : {false, true})
    {
        SCOPED_TRACE(borrow);
        cpu::StressConverged criterion{std::nullopt, 1e-8};
        cpu::minimizer::Minimize opt;
        opt.set_units("lj");
        opt.set_optimizer(cpu::minimizer::AnisotropicCellRelax{cpu::StressTarget::Diagonal{0, std::nullopt, -5e-5}});
        opt.on(minimizer::Phase::force).add(StubForceEvaluator{});
        opt.build();
        if (borrow)
        {
            opt.add_criterion_ref(criterion);
        }
        else
        {
            opt.add_criterion(std::move(criterion));
        }

        EXPECT_FALSE(opt.is_built());
        auto frame = make_trivial_frame();
        opt.run(frame, 1);
        EXPECT_FALSE(opt.converged());
        ASSERT_EQ(opt.plan().lifecycle_only.size(), 1u);
        if (borrow)
        {
            EXPECT_EQ(opt.plan().lifecycle_only.front(), &criterion);
        }
    }
}

TEST(Minimize, RunRejectsNegativeBudget)
{
    cpu::minimizer::Minimize opt;
    cpu::Frame frame;
    EXPECT_THROW(opt.run(frame, -1), std::invalid_argument);
}

TEST(Minimize, RunDoesNotNarrowWideBudget)
{
    auto frame = make_trivial_frame();
    cpu::minimizer::Minimize opt;
    StubOptimizer optimizer;
    StubForceEvaluator force;
    opt.on(ATV::minimizer::Phase::search_direction).add_ref(optimizer);
    opt.on(ATV::minimizer::Phase::force).add_ref(force);
    opt.build();
    EXPECT_EQ(opt.run(frame, ATV::BigInt{1} << 40), 1);
    EXPECT_EQ(optimizer.step_count, 1);
}

// `Minimize` breaks the loop when the metrics a convergence_check component
// publishes satisfy the attached `ForceConverged` criterion, and returns the
// iteration count actually run. Termination is a POLICY, not a class: the
// preset would inject `ForceConverged{}` itself if nothing were attached; the
// two tests below attach it explicitly so they pin the tolerances they judge
// against instead of inheriting whatever the preset's defaults happen to be.
TEST(Minimize, RunStopsAfterTheIterationThatConverges)
{
    cpu::minimizer::Minimize opt;
    StubOptimizer optimizer;
    StubEnergyEvaluator energy;
    ConvergeAtStep converge{/*s=*/3};

    opt.on(ATV::minimizer::Phase::search_direction).add_ref(optimizer);
    opt.on(ATV::minimizer::Phase::force).add_ref(energy);
    opt.on(ATV::minimizer::Phase::convergence_check).add_ref(converge);
    opt.add_criterion(cpu::ForceConverged{});
    opt.build();

    auto frame = make_trivial_frame();
    const BigInt iters = opt.run(frame, /*max_iter=*/100);

    // 0-based step indices 0,1,2,3 — the convergence flips at step==3
    // and the driver breaks AFTER step 3 completes, so iters == 4.
    EXPECT_EQ(iters, 4) << "Expected 4 iterations (0,1,2,3 then break)";
    EXPECT_EQ(optimizer.step_count, 4);
    EXPECT_EQ(converge.launch_count, 4);
}

TEST(Minimize, RunResetsTerminalVerdictAndPollIndexOnReuse)
{
    struct Guard : cpu::Criterion
    {
        BigInt polls = 0;
        void launch(const cpu::LaunchContext& /*ctx*/) override {}
        [[nodiscard]] std::string name() const override { return "cancel"; }
        Verdict verdict(const cpu::LoopState& state) override
        {
            EXPECT_EQ(state.iteration, polls);
            ++polls;
            return state.metrics.max_force == 0 ? Verdict::Stop : Verdict::Continue;
        }
    } guard;
    StubOptimizer optimizer;
    StubEnergyEvaluator energy;
    ConvergeAtStep converge{1};
    cpu::minimizer::Minimize opt;
    opt.on(ATV::minimizer::Phase::search_direction).add_ref(optimizer);
    opt.on(ATV::minimizer::Phase::force).add_ref(energy);
    opt.on(ATV::minimizer::Phase::convergence_check).add_ref(converge);
    opt.add_criterion(cpu::ForceConverged{});
    opt.add_criterion_ref(guard);
    opt.build();

    auto frame = make_trivial_frame();
    // The guard and the convergence requirement vote on the same move.
    EXPECT_EQ(opt.run(frame, BigInt{1} << 40), 2);
    EXPECT_EQ(guard.polls, 2);
    EXPECT_FALSE(opt.converged());
    EXPECT_EQ(opt.stop_reason(), "cancel");

    guard.polls = 0;
    EXPECT_EQ(opt.run(frame, 0), 0);
    EXPECT_EQ(guard.polls, 0);
    EXPECT_EQ(optimizer.step_count, 2);
    EXPECT_FALSE(opt.converged());
    EXPECT_TRUE(opt.stop_reason().empty());

    EXPECT_EQ(opt.run(frame, 1), 1);
    EXPECT_EQ(guard.polls, 1);
    EXPECT_EQ(optimizer.step_count, 3);
    EXPECT_FALSE(opt.converged());
    EXPECT_TRUE(opt.stop_reason().empty());
}

TEST(Minimize, RunSpendsFullBudgetWhenNeverConverged)
{
    cpu::minimizer::Minimize opt;
    StubOptimizer optimizer;
    StubEnergyEvaluator energy;
    ConvergeAtStep never{/*s=*/9999}; // far beyond max_iter

    opt.on(ATV::minimizer::Phase::search_direction).add_ref(optimizer);
    opt.on(ATV::minimizer::Phase::force).add_ref(energy);
    opt.on(ATV::minimizer::Phase::convergence_check).add_ref(never);
    opt.add_criterion(cpu::ForceConverged{});
    opt.build();

    auto frame = make_trivial_frame();
    const BigInt iters = opt.run(frame, /*max_iter=*/7);
    EXPECT_EQ(iters, 7);
    EXPECT_EQ(optimizer.step_count, 7);
}

// ── run: force replay for line-search trials ──────────────────────────────

// StrongWolfe trials re-enter the nested node. Before the `run_slot_` fix
// only `Runtime::step` dispatched the node, and every trial evaluation
// replayed through `run_stage` saw E = 0, f = 0.
TEST(Minimize, RunReentersNestedForceNodeOnStrongWolfeTrials)
{
    // default mode: StrongWolfe
    const NestedRun run = run_on_nested_node(cpu::minimizer::LBFGS{}, 4);

    ASSERT_EQ(run.iterations, 4) << "the loop stopped early; the call-count "
                                    "reference is no longer the full budget";
    EXPECT_GT(run.calls, run.iterations) << "line-search trials never re-entered the nested force source "
                                            "(calls="
                                         << run.calls << ", iterations=" << run.iterations
                                         << ") — Runtime::run_slot_ skips nested driver nodes, so every "
                                            "StrongWolfe trial evaluated a zeroed frame";
}

// Control. `LineSearchMode::Fixed` takes the step without evaluating any
// trial, so the node is entered exactly once per iteration. This is what makes
// the case above a measurement of TRIALS and not of some second dispatch of
// the step.
TEST(Minimize, RunEntersNestedForceNodeOncePerIterationWithFixedStep)
{
    cpu::minimizer::LBFGS fixed;
    fixed.set_line_search(cpu::minimizer::LineSearchMode::Fixed);
    const NestedRun run = run_on_nested_node(std::move(fixed), 4);

    ASSERT_EQ(run.iterations, 4);
    EXPECT_EQ(run.calls, run.iterations + 1) << "Fixed mode evaluates initial forces once, then one force "
                                                "evaluation "
                                                "per iteration, without trial geometries";
}

// ── run: evaluation transaction ───────────────────────────────────────────

TEST(Minimize, RunCommitsAcceptedEvaluationBeforeReturning)
{
    auto frame = displaced_pair();
    HarmonicMethodNode method;
    cpu::minimizer::Minimize opt;
    opt.set_optimizer(cpu::minimizer::LBFGS{});
    opt.on(ATV::minimizer::Phase::force).add_ref(method);
    opt.add_criterion(never_converges());
    opt.build();
    EXPECT_EQ(opt.run(frame, 1), 1);
    EXPECT_GT(method.trials, 0);
    EXPECT_EQ(method.commits, 1);
    EXPECT_DOUBLE_EQ(method.accepted_energy, frame.meta.get(kEnergy));
}

TEST(Minimize, RunDiscardsCandidateEvaluationWhenLaterComponentThrows)
{
    auto frame = displaced_pair();
    HarmonicMethodNode method;
    cpu::minimizer::Minimize opt;
    opt.set_optimizer(cpu::minimizer::LBFGS{});
    opt.on(ATV::minimizer::Phase::force).add_ref(method);
    opt.on(ATV::minimizer::Phase::end_of_step).add(TrialFailure{TrialFailure::Mode::AfterForce});
    opt.build();
    EXPECT_THROW(opt.run(frame, 1), std::runtime_error);
    EXPECT_DOUBLE_EQ(method.accepted_energy, 123.0);
    EXPECT_EQ(method.commits, 0);
    EXPECT_EQ(method.discards, 1);
}

TEST(Minimize, RunRestoresOriginWithoutCommitWhenTrialsFailOrAreRejected)
{
    for (auto mode : {TrialFailure::Mode::Reject, TrialFailure::Mode::Throw})
    {
        auto frame = displaced_pair();
        auto original = frame;
        HarmonicMethodNode method;
        cpu::minimizer::Minimize opt;
        cpu::minimizer::LBFGS optimizer;
        optimizer.set_line_search(cpu::minimizer::LineSearchMode::Armijo);
        opt.set_optimizer(std::move(optimizer));
        opt.on(ATV::minimizer::Phase::force).add_ref(method);
        opt.on(ATV::minimizer::Phase::force).add(TrialFailure{mode}, 10);
        opt.build();
        if (mode == TrialFailure::Mode::Throw)
        {
            // An evaluator failure during a trial is an error.
            EXPECT_THROW(opt.run(frame, 1), std::runtime_error);
            EXPECT_EQ(method.commits, 0);
            EXPECT_DOUBLE_EQ(method.accepted_energy, 123.0);
        }
        else
        {
            // Every trial rejected: the search (and its steepest-descent
            // retry) fails, which stops the loop unconverged at the origin.
            EXPECT_NO_THROW(opt.run(frame, 1));
            EXPECT_FALSE(opt.converged());
            EXPECT_EQ(opt.stop_reason(), "lbfgs_line_search_failed");
            // Only the origin itself, re-evaluated by the normal force phase,
            // can be accepted; no trial geometry is.
            EXPECT_LE(method.commits, 1);
            if (method.commits == 1)
            {
                EXPECT_DOUBLE_EQ(method.accepted_energy, frame.meta.get(kEnergy));
            }
        }
        EXPECT_GT(method.trials, 0);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            EXPECT_EQ(frame.span(kAtom_x)[i], original.span(kAtom_x)[i]);
            EXPECT_EQ(frame.span(kAtom_y)[i], original.span(kAtom_y)[i]);
            EXPECT_EQ(frame.span(kAtom_z)[i], original.span(kAtom_z)[i]);
        }
    }
}

// ── run: output step convention ───────────────────────────────────────────

// `run()` writes the initial state as step 0 (`setup_output`), flags the
// budget's last iteration, and forces the final state out on an early stop
// (`final_output`). Witness: the thermo of the driver. Thermo 3 stopped after
// 7: steps 0, 3, 6 and the final 7 (LAMMPS Min::run forces the last line);
// thermo 0 over a 6-iteration budget: the first and the last step only
// (LAMMPS `thermo 0`).
TEST(Minimize, RunPrintsThermoAtSetupCadenceAndFinalStep)
{
    struct Case
    {
        int every;
        int budget;
        BigInt stop_after; // 0: none
        std::vector<long long> want;
    };
    for (const Case& c : {Case{3, 50, 7, {0, 3, 6, 7}}, Case{0, 6, 0, {0, 6}}, Case{2, 6, 0, {0, 2, 4, 6}}})
    {
        SCOPED_TRACE("every " + std::to_string(c.every) + " budget " + std::to_string(c.budget));
        mo::LogCapture capture;
        {
            cpu::Frame frame = mo::make_frame();
            cpu::minimizer::Minimize opt;
            mo::mount(opt);
            if (c.stop_after > 0)
                opt.add_criterion(mo::StopAfter{c.stop_after});
            opt.set_thermo(c.every, {"step", "pe"});
            opt.build();
            opt.run(frame, c.budget);
        }
        const auto rows = mo::thermo_rows(capture.text());
        std::vector<long long> steps;
        for (const auto& [step, pe] : rows)
        {
            steps.push_back(step);
            const double want = mo::energy_after(static_cast<int>(step));
            EXPECT_NEAR(pe, want, 1e-7 * std::abs(want)) << "step " << step;
        }
        EXPECT_EQ(steps, c.want);
    }
}

TEST(Minimize, RunRejectsMalformedFixedMaskBeforeEvaluation)
{
    for (auto [dtype, width, value] :
         {std::tuple{ColDType::Int, 1, -1}, {ColDType::Int, 1, 2}, {ColDType::Int, 2, 0}, {ColDType::Storage, 1, 0}})
    {
        auto f = make_trivial_frame();
        f.block("atoms").insert("fixed", {dtype, width, ColGroup::Core, 0, kColNone, kDynamicFieldId});
        if (value)
            f.span(minimizer::kAtomFixed)[0] = value;
        cpu::minimizer::Minimize opt;
        opt.set_optimizer(cpu::minimizer::CG{});
        StubForceEvaluator force;
        opt.on(minimizer::Phase::force).add_ref(force);
        opt.build();
        EXPECT_THROW(opt.run(f, 0), std::invalid_argument);
    }
}

TEST(Minimize, RunRejectsNeighborWrapOfFixedAnchor)
{
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(40);
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(minimizer::kAtomFixed)[0] = 1;
    f.span(kAtom_x)[0] = 41;
    cpu::minimizer::Minimize opt;
    opt.set_evaluator(cpu::PairLJCut{mo::kEps, mo::kSigma, mo::kCutoff});
    opt.set_neighbor(cpu::NeighborList<>{mo::kCutoff, mo::kSkin});
    opt.set_optimizer(cpu::minimizer::LBFGS{});
    opt.build();
    EXPECT_THROW(opt.run(f, 0), std::invalid_argument);
    EXPECT_EQ(f.span(kAtom_x)[0], 41);
    EXPECT_EQ(f.span(kAtom_image)(0, 0), 0);
}

TEST(Minimize, RunProjectsBothSidesOfPeriodicPairAfterReverseCommunication)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(16);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = i ? 15.5 : 0.5;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1;
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 2);
    f.add_bond(1, 2, 1);
    f.build_special_list();
    cpu::minimizer::Minimize opt;
    opt.set_units("lj");
    opt.set_evaluator(cpu::PairLJCut{1, 1, 2.5});
    opt.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
    opt.set_optimizer(cpu::minimizer::ProjectedGradient({{1, 1}}, 0.1));
    opt.add_criterion(cpu::minimizer::DistanceConverged(1e-10));
    opt.build();
    opt.run(f, 0);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(f.span(kAtom_fx)[i], i ? -24 : 24, 1e-10);
        EXPECT_NEAR(f.span(minimizer::kDistanceReaction)(i, 0), i ? 24 : -24, 1e-10);
        EXPECT_NEAR(f.span(minimizer::kProjectedGradient)(i, 0), 0, 1e-10);
    }
    EXPECT_NEAR(f.meta.get(kStress)[0], 0, 1e-10);
}

TEST(Minimize, RunRejectsNeighborWrappingOfLockedComponentsIncludingSignedZero)
{
    for (double y : {-0.0, 41.0})
    {
        cpu::Frame f(1);
        f.box = cpu::Box::cubic(40);
        atv_test::minimize::lock_y(f);
        f.span(kAtom_y)[0] = y;
        cpu::minimizer::Minimize opt;
        opt.set_evaluator(cpu::PairLJCut{mo::kEps, mo::kSigma, mo::kCutoff});
        opt.set_neighbor(cpu::NeighborList<>{mo::kCutoff, mo::kSkin});
        opt.set_optimizer(cpu::minimizer::CG{});
        opt.build();
        EXPECT_THROW(opt.run(f, 0), std::invalid_argument);
        EXPECT_EQ(f.span(kAtom_y)[0], y);
        EXPECT_EQ(std::signbit(f.span(kAtom_y)[0]), std::signbit(y));
    }
}
