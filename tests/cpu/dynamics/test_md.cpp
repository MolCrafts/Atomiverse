/// @file tests/cpu/dynamics/test_md.cpp
/// @brief Unit tests of `cpu::md::MD` (cpu/dynamics/md.h): the stopping
///        rule of `run()` (budget, stop request, user criterion), the
///        categorical setters against the raw `on().add()` bindings, the
///        `set_integrator()` replace / reject discipline, and the
///        infrastructure `build()` mounts (the default per-phase plan, per-step
///        stress zeroing, the missing-neighbor-list check, no halo
///        ops, a nested HF method driver accepted at the force phase when HF
///        is built), the rRESPA schedule, and the units of a run at step 0 in
///        every unit style.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/component/bias.h"
#include "atomiverse/cpu/component/constraint.h"
#include "atomiverse/cpu/component/constraint_protocol.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/dynamics/berendsen.h"
#include "atomiverse/cpu/dynamics/fix_addforce.h"
#include "atomiverse/cpu/dynamics/fix_efield.h"
#include "atomiverse/cpu/dynamics/fix_move.h"
#include "atomiverse/cpu/dynamics/fix_oscillating_efield.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/nose_hoover.h"
#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"
#include "atomiverse/cpu/dynamics/nve_limit.h"
#include "atomiverse/cpu/dynamics/nvt_sllod.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#ifdef ATV_HAS_FEM
#include "atomiverse/cpu/dynamics/deform.h"
#include "atomiverse/cpu/multiscale/continuum_contact.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"
#endif
#ifdef ATV_HAS_HF
#include "atomiverse/cpu/scf/methods.h"
#endif
#ifdef ATV_HAS_IO
#include "atomiverse/cpu/io/lammps_coeffs.h"
#include "atomiverse/cpu/io/lammps_data.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/improper_cvff.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"
#ifdef ATV_HAS_KSPACE
#include "atomiverse/cpu/longrange/pppm.h"
#endif
#endif

#include "cpu/driver/driver_test_helpers.h"
#include "support/data_path.h"
#include "support/reference.h"

using atv_test::make_trivial_frame;
using atv_test::NoOpForce;
using atv_test::StubForceEvaluator;
using atv_test::StubIntegrator;

namespace
{

constexpr double kCutoff = 6.0;
constexpr double kEps = 0.0104;
constexpr double kSigma = 3.4;
constexpr double kSkin = 0.3;
constexpr double kDt = 1.0;
constexpr double kT = 300.0;
constexpr double kP = 0.0;

/// @brief MD subclass that snapshots the pending component multiset
/// at the moment `validate_components()` runs (i.e. *after* the
/// infrastructure components are added but before the
/// rules through introspection rather than runtime side effects.
class IntrospectMD : public ATV::cpu::md::MD
{
  public:
    mutable std::map<std::string, int> name_counts;

  protected:
    void validate_components() const override
    {
        for_each_pending([&](const ATV::cpu::Component& c) { ++name_counts[c.name()]; });
        ATV::cpu::md::MD::validate_components();
    }
};

/// A component may REQUEST a stop. It cannot declare convergence: it has no
/// field to write to do so.
struct StopAtStep : ATV::cpu::Component
{
    int stop_at;
    explicit StopAtStep(int s) : stop_at(s) {}
    [[nodiscard]] std::string name() const override { return "stop_at_step"; }
    void launch(const ATV::cpu::LaunchContext& ctx) override
    {
        if (ctx.step >= stop_at && ctx.runtime.loop.status)
        {
            ctx.runtime.loop.status->stop_requested = true;
            ctx.runtime.loop.status->reason = "stop-requested";
        }
    }
};

/// A user-written criterion, defined outside the library's own vocabulary.
class ConvergeAtIteration : public ATV::cpu::Criterion
{
  public:
    /// @brief This criterion must be satisfied for the loop to converge.
    /// @return True.
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }

    explicit ConvergeAtIteration(int at) : at_(at) {}
    [[nodiscard]] std::string name() const override { return "converge_at_iteration"; }
    void launch(const ATV::cpu::LaunchContext& /*ctx*/) override {} // verdict-only
    ATV::Verdict verdict(const ATV::cpu::LoopState& s) override
    {
        return (s.iteration >= at_) ? ATV::Verdict::Converged : ATV::Verdict::Continue;
    }

  private:
    int at_;
};

/// @brief Per-phase (phase, order, name) signature of a compiled Plan.
/// Two Plans are "Plan-equivalent" iff their signatures match exactly.
struct PlanSig
{
    std::vector<std::tuple<int, std::string>> rows; // (phase, name)

    bool operator==(const PlanSig& o) const { return rows == o.rows; }
};

PlanSig signature_of(const ATV::cpu::md::MD& sim)
{
    PlanSig s;
    const auto& p = sim.plan();
    for (const auto& slot : p.slots)
    {
        for (const auto& op : slot.ops)
        {
            s.rows.emplace_back(slot.phase, op.component->name());
        }
    }
    return s;
}

std::string render(const PlanSig& s)
{
    std::string out;
    for (const auto& row : s.rows)
    {
        out += "  phase=" + std::to_string(std::get<0>(row)) + " name=" + std::get<1>(row) + "\n";
    }
    return out;
}

class CustomEndOfStepHook : public ATV::cpu::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "custom_eos_hook"; }
    void launch(const ATV::cpu::LaunchContext& /*ctx*/) override {}
};

/// Constraint and charge-updater stubs for the plan scan.
class StubConstraint : public ATV::cpu::Constraint, public ATV::cpu::ConstraintProvider
{
  public:
    [[nodiscard]] std::string name() const override { return "stub_constraint"; }
    [[nodiscard]] const ATV::cpu::ConstraintProvider* as_constraint() const override { return this; }
    [[nodiscard]] int n_constraints(const ATV::cpu::Context& /*ctx*/, const ATV::cpu::Frame& /*frame*/) const override
    {
        return 0;
    }
    void count_constraints_by_type(const ATV::cpu::Context& /*ctx*/, const ATV::cpu::Frame& /*frame*/,
                                   std::vector<ATV::BigInt>& /*by_type*/) const override
    {
    }
    void launch(const ATV::cpu::LaunchContext& /*ctx*/) override {}
};

class CountingBias : public ATV::cpu::Bias
{
  public:
    [[nodiscard]] std::string name() const override { return "counting_bias"; }
    [[nodiscard]] const std::vector<ATV::BigInt>& budgets() const { return budgets_; }
    [[nodiscard]] int calls() const { return calls_; }

  private:
    void reserve_history(ATV::BigInt launches) override { budgets_.push_back(launches); }
    void launch(const ATV::cpu::LaunchContext& /*ctx*/) override { ++calls_; }

    std::vector<ATV::BigInt> budgets_;
    int calls_ = 0;
};

class StubCharge : public ATV::cpu::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "stub_charge"; }
    [[nodiscard]] bool updates_owned_charges() const override { return true; }
    void launch(const ATV::cpu::LaunchContext& /*ctx*/) override {}
};

bool plan_has_name(const ATV::cpu::md::MD& sim, const char* needle)
{
    std::unordered_set<std::string> names;
    for (const auto& slot : sim.plan().slots)
    {
        for (const auto& op : slot.ops)
        {
            if (op.component)
                names.insert(op.component->name());
        }
    }
    return names.contains(needle);
}

/// @brief Component-name sequence of one compiled Plan phase slot.
std::vector<std::string> slot_names(const ATV::Plan<ATV::cpu::Component>& plan, std::size_t phase)
{
    std::vector<std::string> names;
    for (const auto& op : plan.slots[phase].ops)
        names.push_back(op.component->name());
    return names;
}

} // namespace

// ─── run(): stopping rule ───────────────────────────────────────────

/// A) No criterion ⇒ no early exit. The budget is the only termination.
TEST(MD, RunWithoutCriterionSpendsFullBudget)
{
    using namespace ATV;
    // Components BEFORE the driver: `cpu::md::MD` is continuable, so the component
    // destroy() pass is deferred to ~MD — the driver must be destroyed first (declared
    // last), else its destructor calls virtuals on already-destructed stack components
    // (pure-virtual abort).
    StubIntegrator integ;
    StubForceEvaluator force;
    cpu::md::MD d;

    d.on(md::Phase::initial_integrate).add_ref(integ);
    d.on(md::Phase::force).add_ref(force);
    d.build();

    auto frame = make_trivial_frame();
    d.run(frame, /*n_steps=*/5);
    EXPECT_EQ(integ.step_count, 5);
}

TEST(MD, RunCompilesComponentsMountedAfterTheLastBuild)
{
    using namespace ATV;
    StubIntegrator integ;
    StubForceEvaluator force;
    StopAtStep stop(1);
    cpu::md::MD d;
    d.on(md::Phase::initial_integrate).add_ref(integ);
    d.on(md::Phase::force).add_ref(force);
    EXPECT_FALSE(d.is_built());
    d.build();
    EXPECT_TRUE(d.is_built());
    d.on(md::Phase::end_of_step).add_ref(stop);
    EXPECT_FALSE(d.is_built());
    auto frame = make_trivial_frame();
    d.run(frame, 5);
    EXPECT_TRUE(d.is_built());
    EXPECT_EQ(integ.step_count, 2);

    cpu::md::MD empty;
    auto other = make_trivial_frame();
    EXPECT_THROW(empty.run(other, 1), std::runtime_error);
}

TEST(MD, RunReservesHistoryForEveryBindingOfTheSameBias)
{
    using namespace ATV;
    CountingBias bias;
    CountingBias other;
    StubIntegrator integ;
    cpu::md::MD d;
    d.on(md::Phase::initial_integrate).add_ref(integ);
    d.set_evaluator_ref(bias);
    d.set_evaluator_ref(bias);
    d.set_evaluator_ref(other);
    d.build();
    auto frame = make_trivial_frame();
    d.run(frame, 0);
    d.run(frame, 4);
    d.set_evaluator_ref(bias);
    d.run(frame, 2);
    EXPECT_EQ(bias.budgets(), (std::vector<BigInt>{0, 8, 6}));
    EXPECT_EQ(other.budgets(), (std::vector<BigInt>{0, 4, 2}));
}

TEST(MD, RunStopsReservingAfterLastBiasIsRemoved)
{
    using namespace ATV;
    CountingBias bias;
    StubIntegrator integ;
    StubForceEvaluator force;
    cpu::md::MD d;
    d.on(md::Phase::initial_integrate).add_ref(integ);
    d.set_evaluator_ref(force);
    d.set_evaluator_ref(bias);
    auto frame = make_trivial_frame();
    d.run(frame, 2);
    d.unfix(bias.name());
    d.run(frame, 3);
    EXPECT_EQ(bias.budgets(), (std::vector<BigInt>{2}));
    EXPECT_EQ(integ.step_count, 5);
}

TEST(MD, RunRejectsOverflowBeforeReservingOrLaunchingBias)
{
    using namespace ATV;
    CountingBias bias;
    StubIntegrator integ;
    StopAtStep stop{0};
    cpu::md::MD d;
    d.on(md::Phase::initial_integrate).add_ref(integ);
    d.set_evaluator_ref(bias);
    d.set_evaluator_ref(bias);
    d.on(md::Phase::end_of_step).add_ref(stop);
    auto frame = make_trivial_frame();
    EXPECT_THROW(d.run(frame, std::numeric_limits<BigInt>::max() / 2 + 1), std::overflow_error);
    EXPECT_TRUE(bias.budgets().empty());
    EXPECT_EQ(bias.calls(), 0);
    EXPECT_EQ(integ.step_count, 0);
}

TEST(MD, RunRestoresParentHistoryBudgetAfterPhysicalChild)
{
    using namespace ATV;
    CountingBias bias;
    StubIntegrator inner_integ;
    StubIntegrator outer_integ;
    StubForceEvaluator force;
    cpu::md::MD inner;
    cpu::md::MD outer;
    inner.on(md::Phase::initial_integrate).add_ref(inner_integ);
    inner.set_evaluator_ref(force);
    outer.on(md::Phase::initial_integrate).add_ref(outer_integ);
    outer.set_evaluator_ref(bias);
    outer.set_evaluator_ref(bias);
    outer.on(md::Phase::end_of_step).add_ref(inner, 0, 1);
    auto frame = make_trivial_frame();
    outer.run(frame, 1);
    outer.run(frame, 2);
    EXPECT_EQ(inner_integ.step_count, 3);
    EXPECT_EQ(bias.budgets(), (std::vector<BigInt>{2, 4}));
}

#ifdef ATV_HAS_FEM
TEST(MD, BuildAllowsMassProjectionWithForcesAndRecorders)
{
    using namespace ATV;
    cpu::md::MD sim;
    sim.set_observer(cpu::ElasticSolid{1, cpu::SolidCoupling::MassProjection});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_observer(cpu::md::InitVelocity{kT, 123});
    sim.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_neighbor(cpu::NeighborList<>{kCutoff, kSkin});
    sim.set_thermo(10);
    EXPECT_NO_THROW(sim.build());
}

TEST(MD, BuildKeepsOrdinarySolidWithTieAndThermostat)
{
    using namespace ATV;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_observer(cpu::ElasticSolid{1});
    sim.set_observer(cpu::ContinuumTie{1});
    sim.set_thermostat(cpu::md::Berendsen{kT, 10, kDt});
    EXPECT_NO_THROW(sim.build());
}

TEST(MD, BuildRejectsConflictingMassProjectionUpdates)
{
    using namespace ATV;
    const auto conflict = [](auto other) {
        cpu::md::MD sim;
        sim.set_integrator(cpu::md::VelocityVerlet{kDt});
        sim.set_observer(cpu::ElasticSolid{1, cpu::SolidCoupling::MassProjection});
        sim.set_observer(std::move(other));
        EXPECT_THROW(sim.build(), std::invalid_argument);
    };
    conflict(cpu::ElasticSolid{1});
    conflict(cpu::ElasticSolid{1, cpu::SolidCoupling::MassProjection});
    conflict(cpu::ContinuumTie{1});
    conflict(cpu::ContinuumContact{1});
    conflict(cpu::md::Deform{cpu::md::Deform::Mode::erate, 0.01, kDt});
    conflict(cpu::md::FixAddForce{1, 0, 0, 1});
    conflict(cpu::md::ZeroMomentum{});
    conflict(cpu::md::Berendsen{kT, 10, kDt});
}

TEST(MD, BuildChecksNodalForcesByContractInTheForceSlot)
{
    using namespace ATV;
    struct Contact : cpu::ContinuumContact
    {
        using ContinuumContact::ContinuumContact;
        [[nodiscard]] std::string name() const override { return "other_contact"; }
    };
    struct AtomicForce : NoOpForce
    {
        [[nodiscard]] std::string name() const override { return "continuum_contact"; }
    };
    const auto build = [](cpu::Component& force) {
        cpu::md::MD sim;
        sim.set_integrator(cpu::md::VelocityVerlet{kDt});
        sim.set_observer(cpu::ElasticSolid{1, cpu::SolidCoupling::MassProjection});
        sim.on(md::Phase::force).add_ref(force);
        sim.build();
    };
    Contact contact{1};
    AtomicForce atomic;
    EXPECT_THROW(build(contact), std::invalid_argument);
    EXPECT_NO_THROW(build(atomic));
}

TEST(MD, BuildRequiresOrdinaryVerletForMassProjection)
{
    using namespace ATV;
    cpu::ElasticSolid solid{1, cpu::SolidCoupling::MassProjection};
    cpu::md::MD capped;
    capped.set_integrator(cpu::md::NVELimit{kDt, 0.1});
    capped.set_observer_ref(solid);
    EXPECT_THROW(capped.build(), std::invalid_argument);

    cpu::md::MD multirate;
    multirate.set_integrator(cpu::md::VelocityVerlet{kDt});
    multirate.set_respa(md::Respa({2}));
    multirate.set_observer_ref(solid);
    EXPECT_THROW(multirate.build(), std::invalid_argument);
}

TEST(MD, BuildChecksActualMassProjectionBindings)
{
    using namespace ATV;
    using md::Phase;
    cpu::ElasticSolid solid{1, cpu::SolidCoupling::MassProjection};
    cpu::md::MD missing;
    missing.set_integrator(cpu::md::VelocityVerlet{kDt});
    missing.set_evaluator_ref(solid);
    EXPECT_THROW(missing.build(), std::invalid_argument);

    cpu::md::MD duplicate;
    duplicate.set_integrator(cpu::md::VelocityVerlet{kDt});
    duplicate.set_observer_ref(solid);
    duplicate.on(Phase::post_force).add_ref(solid);
    EXPECT_THROW(duplicate.build(), std::invalid_argument);

    cpu::md::VelocityVerlet verlet{kDt};
    cpu::md::MD reversed;
    reversed.set_observer_ref(solid);
    reversed.on(Phase::initial_integrate).add_ref(verlet, 20);
    reversed.on(Phase::final_integrate).add_ref(verlet);
    EXPECT_THROW(reversed.build(), std::invalid_argument);

    cpu::md::MD incomplete;
    incomplete.set_observer_ref(solid);
    incomplete.on(Phase::initial_integrate).add_ref(verlet);
    EXPECT_THROW(incomplete.build(), std::invalid_argument);
}
#endif

TEST(MD, UnfixReturnsDrivenTypeToVerletBetweenChunks)
{
    using namespace ATV;
    auto frame = make_trivial_frame();
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{0.5});
    sim.set_evaluator(NoOpForce{});
    sim.set_observer(cpu::md::FixMove{1, 0, 0, 0});
    sim.run(frame, 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 0.5);
    sim.unfix("fix_move");
    // Free drift continues at the last prescribed velocity.
    sim.run(frame, 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 1);
}

TEST(MD, RunRejectsSecondLiveMotionForSameType)
{
    using namespace ATV;
    auto frame = make_trivial_frame();
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{0.5});
    sim.set_evaluator(NoOpForce{});
    sim.set_observer(cpu::md::FixMove{1, 0, 0, 0});
    sim.run(frame, 1);
    struct Duplicate : cpu::md::FixMove
    {
        using FixMove::FixMove;
        void build(const cpu::BuildContext& /*ctx*/) override { ADD_FAILURE() << "Duplicate motion reached build"; }
    };
    sim.set_observer(Duplicate{0, 1, 0, 0});
    EXPECT_THROW(sim.run(frame, 1), std::invalid_argument);
}

TEST(MD, RunNestedUsesChildMotionAndRestoresParentSelection)
{
    using namespace ATV;
    struct CheckParent : cpu::Component
    {
        [[nodiscard]] std::string name() const override { return "check_parent"; }
        void launch(const cpu::LaunchContext& ctx) override
        {
            const auto types = ctx.runtime.md.driven_types;
            ASSERT_EQ(types.size(), 1u);
            EXPECT_EQ(types.front(), 0);
        }
    };
    auto frame = make_trivial_frame(2);
    frame.span(kAtom_type)[1] = 1;
    cpu::md::MD child;
    cpu::md::MD parent;
    for (auto* sim : {&parent, &child})
    {
        sim->set_integrator(cpu::md::VelocityVerlet{0.5});
        sim->set_evaluator(NoOpForce{});
    }
    parent.set_observer(cpu::md::FixMove{1, 0, 0, 0});
    child.set_observer(cpu::md::FixMove{0, 1, 0, 1});
    parent.on(md::Phase::end_of_step).add_ref(child, 0, 1);
    parent.on(md::Phase::end_of_step).add(CheckParent{}, 1);
    parent.run(frame, 1);
    // Type 0 moves once under prescription and once freely in the child.
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_y)[1], 0.5);
}

TEST(MD, RunRejectsNestedHistoryBiasBeforeStepping)
{
    using namespace ATV;
    struct HistoryBias : cpu::Bias
    {
        [[nodiscard]] std::string name() const override { return "history_bias"; }
        [[nodiscard]] bool requires_md_history() const override { return true; }
        void launch(const cpu::LaunchContext& /*ctx*/) override
        {
            ADD_FAILURE() << "History bias launched without a budget";
        }
    } bias;
    StubIntegrator inner_integ;
    StubIntegrator outer_integ;
    StubForceEvaluator force;
    cpu::md::MD inner;
    cpu::md::MD outer;
    inner.on(md::Phase::initial_integrate).add_ref(inner_integ);
    inner.set_evaluator_ref(bias);
    outer.on(md::Phase::initial_integrate).add_ref(outer_integ);
    outer.on(md::Phase::force).add_ref(force);
    outer.on(md::Phase::end_of_step).add_ref(inner, 0, 5);
    outer.build();
    auto frame = make_trivial_frame();
    try
    {
        outer.run(frame, 1);
        FAIL() << "Expected nested history rejection";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string(error.what()).find("history_bias: use MD"), std::string::npos);
    }
    EXPECT_EQ(outer_integ.step_count, 0);
}

/// B) A component that requests a stop still stops the loop.
TEST(MD, RunStopsAfterStepThatRequestsStop)
{
    using namespace ATV;
    StubIntegrator integ;
    StubForceEvaluator force;
    StopAtStep stopper{3};
    cpu::md::MD d;

    d.on(md::Phase::initial_integrate).add_ref(integ);
    d.on(md::Phase::force).add_ref(force);
    d.on(md::Phase::end_of_step).add_ref(stopper);
    d.build();

    auto frame = make_trivial_frame();
    d.run(frame, /*n_steps=*/10);
    // Steps 0,1,2,3 run; at step 3 the stopper flips stop_requested and the driver
    // breaks after the step.
    EXPECT_EQ(integ.step_count, 4);
}

/// C) THE NEW CAPABILITY: a user criterion halts an MD run. Dynamics does not "ignore
/// converged" any more — it simply has no default criterion, so nothing converges it
/// unless the user says what convergence would mean.
TEST(MD, RunStopsWhenUserCriterionConverges)
{
    using namespace ATV;
    StubIntegrator integ;
    StubForceEvaluator force;
    cpu::md::MD d;

    d.on(md::Phase::initial_integrate).add_ref(integ);
    d.on(md::Phase::force).add_ref(force);
    d.add_criterion(ConvergeAtIteration{2});
    d.build();

    auto frame = make_trivial_frame();
    d.run(frame, /*n_steps=*/10);
    EXPECT_EQ(integ.step_count, 3) << "iterations 0,1,2 run; the criterion halts after 2";
}

// ─── categorical setters vs raw on().add() ─────────────────────────

TEST(MD, SetIntegratorBindsVelocityVerletLikeRawAddPath)
{
    using namespace ATV;
    cpu::md::MD via_setters;
    via_setters.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
    via_setters.set_neighbor(cpu::NeighborList<>{kCutoff, kSkin});
    via_setters.set_integrator(cpu::md::VelocityVerlet{kDt});
    via_setters.build();

    // Declared BEFORE the driver: the Plan borrows it, so it must outlive
    // `via_raw` (locals destruct in reverse declaration order).
    cpu::md::VelocityVerlet vv{kDt};

    cpu::md::MD via_raw;
    via_raw.on(md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    // set_neighbor binds at the dedicated `neighbor` phase @ -10 (the
    // LAMMPS-granular skeleton), so the raw mirror must too.
    via_raw.on(md::Phase::neighbor).add(cpu::NeighborList<>{kCutoff, kSkin}, -10);
    // VelocityVerlet::default_bindings() = {initial_integrate @ 0,
    // final_integrate @ 0} — the kick-drift-kick split. BOTH, one instance.
    via_raw.on(md::Phase::initial_integrate).add_ref(vv, 0);
    via_raw.on(md::Phase::final_integrate).add_ref(vv, 0);
    via_raw.build();

    const auto sa = signature_of(via_setters);
    const auto sr = signature_of(via_raw);
    EXPECT_EQ(sa, sr) << "categorical setters:\n" << render(sa) << "raw add() path:\n" << render(sr);
}

TEST(MD, SetIntegratorBindsNoseHooverNHLikeRawAddPath)
{
    using namespace ATV;

    cpu::md::MD via_setters;
    via_setters.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
    via_setters.set_neighbor(cpu::NeighborList<>{kCutoff, kSkin});
    via_setters.set_integrator(cpu::md::NoseHooverNH{300.0, 100.0, 0.0, 1000.0, kDt});
    via_setters.build();

    // The multi-phase component is declared before the driver that
    // borrows it.
    cpu::md::NoseHooverNH npt{300.0, 100.0, 0.0, 1000.0, kDt};

    cpu::md::MD via_raw;
    via_raw.on(md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    via_raw.on(md::Phase::neighbor).add(cpu::NeighborList<>{kCutoff, kSkin}, -10);
    // NoseHooverNH::default_bindings() = {initial_integrate @ 0,
    // final_integrate @ 0, end_of_step @ -40} — the MTK half-steps plus the
    // chain/barostat bookkeeping. All three, one instance.
    via_raw.on(md::Phase::initial_integrate).add_ref(npt, 0);
    via_raw.on(md::Phase::final_integrate).add_ref(npt, 0);
    via_raw.on(md::Phase::end_of_step).add_ref(npt, -40);
    via_raw.build();

    const auto sa = signature_of(via_setters);
    const auto sr = signature_of(via_raw);
    EXPECT_EQ(sa, sr) << "categorical setters:\n" << render(sa) << "raw add() path:\n" << render(sr);
}

namespace
{
struct NphPair
{
    ATV::cpu::Frame frame{2};
    ATV::cpu::md::NoseHooverNH nph;
    ATV::cpu::md::MD sim;

    NphPair(double reference, int chain, bool bath) : nph{reference, 0, 0.002, 0.5, 0.002, 0, 3, chain}
    {
        using namespace ATV;
        frame.box = cpu::Box::cubic(8);
        // Reverse the input rows so a row-wise comparison cannot pass by accident.
        for (int i = 0; i < 2; ++i)
        {
            frame.span(kAtom_tag)[i] = 2 - i;
            frame.span(kAtom_mass)[i] = 1;
            frame.span(kAtom_type)[i] = 1;
            frame.span(kAtom_x)[i] = i == 0 ? 4.14 : 3;
            frame.span(kAtom_y)[i] = i == 0 ? 3.32 : 3;
            frame.span(kAtom_z)[i] = i == 0 ? 3.25 : 3;
            frame.span(kAtom_vx)[i] = i == 0 ? -0.6 : 0.6;
            frame.span(kAtom_vy)[i] = i == 0 ? 0.4 : -0.4;
            frame.span(kAtom_vz)[i] = i == 0 ? -0.3 : 0.3;
        }
        sim.set_units("lj");
        sim.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
        sim.set_evaluator(cpu::PairLJCut{1, 1, 2.5});
        sim.set_integrator_ref(nph);
        sim.enable_profiling(ProfileLevel::off);
        if (bath)
            sim.set_thermostat(cpu::md::Berendsen{0.8, 0.04, 0.002});
    }

    void check(const std::array<double, 27>& row) const
    {
        using namespace ATV;
        ASSERT_EQ(frame.nlocal(), 2);
        const auto tags = frame.span(kAtom_tag);
        ASSERT_NE(tags[0], tags[1]);
        double kinetic = 0;
        for (int i = 0; i < 2; ++i)
        {
            ASSERT_TRUE(tags[i] == 1 || tags[i] == 2);
            const std::size_t offset = tags[i] == 1 ? 0 : 3;
            const std::array x{kAtom_x, kAtom_y, kAtom_z};
            const std::array v{kAtom_vx, kAtom_vy, kAtom_vz};
            const std::array f{kAtom_fx, kAtom_fy, kAtom_fz};
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const auto j = offset + axis;
                const double speed = frame.span(v.at(axis))[i];
                EXPECT_NEAR(frame.span(x.at(axis))[i], row.at(9 + j), 1e-8 * std::abs(row.at(9 + j)));
                EXPECT_NEAR(speed, row.at(15 + j), 1e-8);
                EXPECT_NEAR(frame.span(f.at(axis))[i], row.at(21 + j), 1e-8 * std::abs(row.at(21 + j)));
                kinetic += 0.5 * speed * speed;
            }
        }
        EXPECT_NEAR(frame.meta.get(kKinetic), kinetic, 1e-12 * std::abs(kinetic));
        const double volume = frame.box.volume();
        double trace = 0;
        for (int axis = 0; axis < 3; ++axis)
            trace += frame.meta.get(kStress)[axis] + frame.meta.get(kStressKinetic)[axis];
        const double pressure = trace / (3 * volume);
        const double potential = frame.meta.get(kEnergy);
        const double total = potential + kinetic;
        const std::array thermo{
            nph.reference_temperature(), 2 * kinetic / 3, pressure, volume, potential, kinetic, total,
            total + pressure * volume};
        for (std::size_t i = 0; i < thermo.size(); ++i)
        {
            const double scale = std::abs(row.at(i));
            EXPECT_NEAR(thermo.at(i), row.at(i), 1e-8 * (i < 4 ? std::max(1., scale) : scale)) << "thermo " << i;
        }
        EXPECT_NEAR(frame.meta.get(kThermostatEnergy), row[8], std::max(1e-10, 1e-8 * std::abs(row[8])));
    }
};
} // namespace

// LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), periodic LJ pair above,
// lj/cut shifted, no tail, neighbor delay 0 every 1 check yes. fix p all
// nph iso 0.002 0.002 0.5 mtk yes fixedpoint 0 0 0, optionally followed
// by fix bath all temp/berendsen 0.8 0.8 0.04. Runs use pre no after setup.
// nph.npy axes in loop order: pchain, ptemp (0 means omitted), bath, step.
// Each row contains T0, unnormalized thermo temp press vol pe ke etotal
// enthalpy f_bath (zero if absent), then gather_atoms x, v, f in tag order.
TEST(MD, RunMatchesNphTrajectoryByTagAcrossChunks)
{
    using namespace ATV;
    atv_test::Reference pins("nph");
    constexpr std::array<BigInt, 4> steps{0, 1, 3, 8};
    for (int chain : {3, 0})
    {
        for (double reference : {0., 0.9})
        {
            for (bool bath : {false, true})
            {
                std::array<std::array<double, 27>, 4> rows{};
                pins(rows);
                for (bool split : {false, true})
                {
                    NphPair pair(reference, chain, bath);
                    BigInt previous = 0;
                    for (std::size_t i = 0; i < steps.size(); ++i)
                    {
                        const auto step = steps.at(i);
                        if (!split && step != 0 && step != steps.back())
                            continue;
                        SCOPED_TRACE(::testing::Message() << "chain " << chain << ", ptemp " << reference << ", bath "
                                                          << bath << ", split " << split << ", step " << step);
                        pair.sim.run(pair.frame, step - previous);
                        pair.check(rows.at(i));
                        previous = step;
                    }
                }
            }
        }
    }
}

TEST(MD, RunAppliesOneExternalRescaleAfterNph)
{
    using namespace ATV;
    NphPair bare(0.9, 3, false);
    NphPair driven(0.9, 3, true);
    bare.sim.run(bare.frame, 1);
    driven.sim.run(driven.frame, 1);
    const auto& first = bare.frame;
    const auto& second = driven.frame;
    EXPECT_EQ(first.box.volume(), second.box.volume());
    // Berendsen et al. (1984), Eq. 11, dt/tau = 0.05 and 3 kT/2 = 1.2.
    const double pre = first.meta.get(kKinetic);
    const double scale = std::sqrt(1 + 0.05 * (1.2 / pre - 1));
    EXPECT_GT(std::abs(scale - 1), 0.01);
    EXPECT_GT(std::abs(scale - scale * scale), 0.01);
    for (int i = 0; i < 2; ++i)
    {
        for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
            EXPECT_EQ(first.span(key)[i], second.span(key)[i]);
        for (const auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            EXPECT_EQ(first.span(key)[i], second.span(key)[i]);
        for (const auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
        {
            const double expected = scale * first.span(key)[i];
            EXPECT_NEAR(second.span(key)[i], expected, 1e-12 * std::abs(expected));
        }
    }
    const double post = second.meta.get(kKinetic);
    const double conserved = first.meta.get(kConserved) + post - pre;
    EXPECT_NEAR(post, scale * scale * pre, 1e-12 * scale * scale * pre);
    EXPECT_NEAR(second.meta.get(kThermostatEnergy), pre - post, 1e-12 * std::abs(pre - post));
    EXPECT_NEAR(second.meta.get(kConserved), conserved, 1e-12 * std::abs(conserved));
}

TEST(MD, BuildOrdersBorrowedNphByFinalCoupling)
{
    using namespace ATV;
    cpu::md::NoseHooverNH nph{0.9, 0, 0.002, 0.5, 0.002};
    cpu::md::Berendsen bath{0.8, 0.04, 0.002};
    cpu::md::MD sim;
    sim.set_evaluator(NoOpForce{});
    nph.set_couple_xy(true);
    sim.set_integrator_ref(nph);
    nph.set_couple_xy(false);
    sim.set_integrator_ref(nph);
    sim.set_thermostat_ref(bath);
    sim.build();

    // Isotropic pressure uses pre-bath kinetic energy. Switching back to
    // lateral coupling restores the ordinary end-of-step order.
    const auto end = slot_of(md::Phase::end_of_step);
    EXPECT_EQ(slot_names(sim.plan(), end),
              (std::vector<std::string>{"zero_kinetic", "kinetic_energy", "reduce", nph.name(), bath.name()}));
    nph.set_couple_xy(true);
    sim.build();
    EXPECT_EQ(slot_names(sim.plan(), end),
              (std::vector<std::string>{"zero_kinetic", "kinetic_energy", "reduce", bath.name(), nph.name()}));
}

TEST(MD, OnAddPlacesCustomHookBesideSetterComponents)
{
    using namespace ATV;
    cpu::md::MD sim;
    sim.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_neighbor(cpu::NeighborList<>{kCutoff, kSkin});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    // User-defined hook through the public escape hatch:
    sim.on(md::Phase::end_of_step).add(CustomEndOfStepHook{}, +50);
    sim.build();

    const auto sig = signature_of(sim);
    bool found = false;
    int found_phase = -1;
    for (const auto& row : sig.rows)
    {
        if (std::get<1>(row) == "custom_eos_hook")
        {
            found = true;
            found_phase = std::get<0>(row);
            break;
        }
    }
    EXPECT_TRUE(found) << "custom hook missing from compiled Plan:\n" << render(sig);
    EXPECT_EQ(found_phase, ATV::slot_of(md::Phase::end_of_step));
}

// ─── set_integrator(): singular discipline ─────────────────────────

// LAMMPS `fix ID style args` with an existing ID of the same style: the new
// one replaces the old. A free atom (its partner beyond the cutoff) moves
// v·dt per step, so the dt it moved by names the integrator that ran.
TEST(MD, SetIntegratorReplacesIntegratorOfSameType)
{
    ATV::cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(ATV::kAtom_x)[i] = 5.0 + 20.0 * i;
        frame.span(ATV::kAtom_y)[i] = 15.0;
        frame.span(ATV::kAtom_z)[i] = 15.0;
        frame.span(ATV::kAtom_vx)[i] = 0.25;
        frame.span(ATV::kAtom_mass)[i] = 1.0;
        frame.span(ATV::kAtom_tag)[i] = i + 1;
    }
    frame.box = ATV::cpu::Box::cubic(40.0);
    ATV::cpu::md::MD sim;
    sim.set_evaluator(ATV::cpu::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_neighbor(ATV::cpu::NeighborList<>{kCutoff, kSkin});
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{0.5});
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{2.0});
    sim.build();
    sim.run(frame, 3);
    for (int i = 0; i < 2; ++i)
    {
        const int tag = static_cast<int>(frame.span(ATV::kAtom_tag)[i]);
        EXPECT_NEAR(frame.span(ATV::kAtom_x)[i], 5.0 + 20.0 * (tag - 1) + 0.25 * 2.0 * 3, 1e-12);
    }
}

TEST(MD, SetIntegratorRejectsDifferentTypeAfterFirst)
{
    ATV::cpu::md::MD sim;
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{kDt});
    EXPECT_THROW(sim.set_integrator(ATV::cpu::md::NoseHooverNH{kT, 100.0, kP, 1000.0, kDt}), std::invalid_argument);
}

// ─── build(): infrastructure mounts ────────────────────────────────

TEST(MD, BuildMountsDefaultPlanShape)
{
    ATV::cpu::md::MD sim;
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{0.01});
    NoOpForce force;
    sim.set_evaluator_ref(force);
    sim.build();

    const auto& plan = sim.plan();
    ASSERT_EQ(plan.slots.size(), static_cast<std::size_t>(ATV::md::Phase::COUNT));
    using P = ATV::md::Phase;
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::initial_integrate)),
              (std::vector<std::string>{"velocity_verlet"}));
    EXPECT_TRUE(slot_names(plan, static_cast<std::size_t>(P::post_integrate)).empty());
    EXPECT_TRUE(slot_names(plan, static_cast<std::size_t>(P::pre_exchange)).empty());
    EXPECT_TRUE(slot_names(plan, static_cast<std::size_t>(P::pre_neighbor)).empty());
    EXPECT_TRUE(slot_names(plan, static_cast<std::size_t>(P::neighbor)).empty());
    // zero_stress is a default too: force styles accumulate the virial on
    // every force phase, and without it an unconsumed `stress` summed over
    // all steps (and was exported so by to_molpy / the recorders).
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::pre_force)),
              (std::vector<std::string>{"zero_forces", "zero_energy", "zero_stress"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::force)), (std::vector<std::string>{"noop_force"}));
    EXPECT_TRUE(slot_names(plan, static_cast<std::size_t>(P::post_force)).empty());
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::final_integrate)),
              (std::vector<std::string>{"velocity_verlet"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::end_of_step)),
              (std::vector<std::string>{"zero_kinetic", "kinetic_energy", "reduce"}));
}

// With a pair evaluator and a neighbor list the plan keeps `reduce` and
// mounts no halo / migration component.
TEST(MD, BuildMountsReduceWithoutHaloPluginsForNeighborList)
{
    ATV::cpu::md::MD sim;
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{1.0});
    sim.set_evaluator(ATV::cpu::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_neighbor(ATV::cpu::NeighborList<>{kCutoff, kSkin});
    sim.build();

    EXPECT_TRUE(plan_has_name(sim, "reduce")) << "Reduce must stay on the MD Plan";
    for (const char* dead :
         {"halo_send", "halo_recv", "migrate", "halo_refresh_x", "halo_refresh_v", "halo_refresh_q", "halo_refresh"})
        EXPECT_FALSE(plan_has_name(sim, dead)) << "dead comm plugin still on the MD Plan: " << dead;
}

TEST(MD, BuildMountsZeroStressOnceBeforeForce)
{
    IntrospectMD sim;
    sim.set_evaluator(ATV::cpu::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_neighbor(ATV::cpu::NeighborList<>{kCutoff, kSkin});
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{kDt});
    for (int compile = 0; compile < 2; ++compile)
    {
        sim.name_counts.clear();
        ASSERT_NO_THROW(sim.build());
        EXPECT_EQ(sim.name_counts["zero_stress"], 1);
        for (const auto& slot : sim.plan().slots)
        {
            for (const auto& op : slot.ops)
            {
                if (op.component->name() == "zero_stress")
                {
                    EXPECT_EQ(slot.phase, ATV::slot_of(ATV::md::Phase::pre_force));
                }
            }
        }
    }
}

// The pair virial in `stress` is the virial of the step, also when nothing
// consumes it: two-row argon frozen in place (v = 0, dt = 1e-9 fs) gives the
// same virial after one step as after three. A missing ZeroStress made it a
// running sum over the setup evaluation and every step (2× vs 4×).
TEST(MD, RunLeavesPerStepVirialInUnconsumedStress)
{
    auto run = [](int steps) {
        ATV::cpu::Frame frame(10);
        for (int i = 0; i < 10; ++i)
        {
            const int row = i / 5;
            frame.span(ATV::kAtom_x)[i] = 8.0 + 3.8 * (i % 5);
            frame.span(ATV::kAtom_y)[i] = 10.0 + 3.8 * row;
            frame.span(ATV::kAtom_z)[i] = 15.0;
            frame.span(ATV::kAtom_mass)[i] = 39.948;
            frame.span(ATV::kAtom_type)[i] = 18;
        }
        frame.box = ATV::cpu::Box::cubic(30.0);
        ATV::cpu::md::MD sim;
        sim.set_evaluator(ATV::cpu::PairLJCut{kEps, kSigma, kCutoff});
        sim.set_neighbor(ATV::cpu::NeighborList<>{kCutoff, kSkin});
        sim.set_integrator(ATV::cpu::md::VelocityVerlet{1e-9});
        sim.build();
        sim.run(frame, steps);
        return frame.meta.get(ATV::kStress);
    };
    const auto one = run(1);
    const auto three = run(3);
    ASSERT_NE(one[0], 0.0) << "the LJ rows must produce a virial";
    for (int c = 0; c < 6; ++c)
        EXPECT_NEAR(three[c], one[c], 1e-12 + 1e-9 * std::abs(one[c])) << "stress[" << c << "]";
}

TEST(MD, BuildRejectsPairPotentialWithoutNeighborList)
{
    ATV::cpu::md::MD sim;
    sim.set_evaluator(ATV::cpu::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{kDt});
    // No set_neighbor → build() throws naming the offending evaluator.
    try
    {
        sim.build();
        FAIL() << "expected throw — pair evaluator registered without "
                  "set_neighbor";
    }
    catch (const std::runtime_error& e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("neighbor"), std::string::npos) << msg;
        EXPECT_NE(msg.find("lj"), std::string::npos) << msg;
    }
}

TEST(MD, BuildAcceptsPairPotentialWithNeighborList)
{
    ATV::cpu::md::MD sim;
    sim.set_evaluator(ATV::cpu::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_neighbor(ATV::cpu::NeighborList<>{kCutoff, kSkin});
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{kDt});
    EXPECT_NO_THROW(sim.build());
}

// Constraint and charge-updater ghost refresh is owned by the plugin packer
// (`forward_comm(*this)` / `ChargePacker`), not by a plan op.
TEST(MD, BuildAddsNoHaloRefreshOpForConstraintOrChargeUpdater)
{
    using namespace ATV;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{1.0});
    sim.set_evaluator(cpu::PairLJCut{0.0103, 3.4, 2.5});
    sim.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
    StubConstraint constraint;
    StubCharge charge;
    sim.on(ATV::md::Phase::post_integrate).add_ref(constraint);
    sim.on(ATV::md::Phase::pre_force).add_ref(charge);
    sim.build();
    EXPECT_FALSE(plan_has_name(sim, "halo_refresh_x"));
    EXPECT_FALSE(plan_has_name(sim, "halo_refresh_v"));
    EXPECT_FALSE(plan_has_name(sim, "halo_refresh_q"));
    EXPECT_FALSE(plan_has_name(sim, "halo_refresh"));
}

#ifdef ATV_HAS_HF
TEST(MD, BuildAcceptsNestedRhfMethodDriverAtForcePhase)
{
    using namespace ATV;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{0.5});
    sim.on(md::Phase::force).add(cpu::scf::RHF{cpu::scf::BasisSet::STO3G});
    EXPECT_NO_THROW(sim.build());
}
#endif

TEST(MD, SetRespaStoresValidatedLevelSchedule)
{
    ATV::cpu::md::MD driver;
    EXPECT_EQ(driver.respa(), nullptr);
    driver.set_respa(ATV::md::Respa({4}));
    ASSERT_NE(driver.respa(), nullptr);
    EXPECT_EQ(driver.respa()->loop(0), 4);
    ATV::md::Respa invalid({4});
    invalid.set_level(ATV::md::RespaTerm::bond, 2);
    invalid.set_level(ATV::md::RespaTerm::pair, 1);
    EXPECT_THROW(driver.set_respa(invalid), std::invalid_argument);
    EXPECT_EQ(driver.respa()->loop(0), 4);
}

TEST(MD, SetRespaIsRefusedAfterTheFirstRun)
{
    using namespace ATV;
    StubIntegrator integ;
    StubForceEvaluator force;
    cpu::md::MD d;
    d.on(md::Phase::initial_integrate).add_ref(integ);
    d.on(md::Phase::force).add_ref(force);
    d.build();
    auto frame = make_trivial_frame();
    d.run(frame, 1);
    EXPECT_THROW(d.set_respa(md::Respa({2})), std::logic_error);
}

namespace
{
/// Constant force of the pair term, spring -x of any other term.
struct RespaForce : ATV::cpu::Potential
{
    ATV::md::RespaTerm term;
    int launches = 0;
    explicit RespaForce(ATV::md::RespaTerm t) : term(t) {}
    [[nodiscard]] std::string name() const override { return "respa_term"; }
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return term; }
    void launch(const ATV::cpu::LaunchContext& ctx) override
    {
        ++launches;
        ctx.frame.span(ATV::kAtom_fx)[0] += term == ATV::md::RespaTerm::pair ? 0.5 : -ctx.frame.span(ATV::kAtom_x)[0];
    }
};

template <typename Bias>
struct CountedBias : Bias
{
    using Bias::Bias;
    int calls = 0;
    void launch(const ATV::cpu::LaunchContext& ctx) override
    {
        ++calls;
        Bias::launch(ctx);
    }
};

struct EndpointCSVR : ATV::cpu::md::FixCSVR
{
    using FixCSVR::FixCSVR;
    int calls = 0;
    void launch(const ATV::cpu::LaunchContext& ctx) override
    {
        ++calls;
        EXPECT_EQ(ctx.runtime.md.respa_level, -1);
        EXPECT_DOUBLE_EQ(ctx.frame.span(ATV::kAtom_fx)[0], 1.5);
        FixCSVR::launch(ctx);
    }
};
} // namespace

TEST(MD, RunRefreshesOnlyTheSelectedRespaBiasLevels)
{
    using namespace ATV;
    for (bool post_field : {false, true})
    {
        CountedBias<cpu::md::FixEfield> field{0.5, 0, 0};
        CountedBias<cpu::md::FixAddForce> load{1, 0, 0, 1, true};
        EndpointCSVR bath{1, 1, 0.001, 42};
        md::Respa schedule({2, 3});
        schedule.set_level(md::RespaTerm::efield, 1);
        schedule.set_level(md::RespaTerm::addforce, 2);
        cpu::md::MD sim;
        sim.set_units("lj");
        sim.set_respa(schedule);
        sim.set_integrator(cpu::md::VelocityVerlet{0.001});
        sim.set_thermostat_ref(bath);
        if (post_field)
        {
            sim.on(md::Phase::post_force).add_ref(field, 100);
            sim.set_evaluator_ref(load);
        }
        else
        {
            sim.set_evaluator_ref(field);
            sim.on(md::Phase::post_force).add_ref(load, 100);
        }
        sim.build();
        auto frame = make_trivial_frame(2);
        frame.span(kAtom_type)[0] = 1;
        frame.span(kAtom_type)[1] = 2;
        frame.span(kAtom_charge)[0] = 1;
        frame.span(kAtom_charge)[1] = -1;
        frame.span(kAtom_x)[0] = 2;
        frame.span(kAtom_x)[1] = 4;
        frame.span(kAtom_vx)[0] = 1;
        frame.span(kAtom_vx)[1] = -1;
        sim.run(frame, 0);
        EXPECT_EQ(field.calls, 1);
        EXPECT_EQ(load.calls, 1);
        EXPECT_EQ(bath.calls, 0);
        sim.run(frame, 1);
        sim.run(frame, 3);
        EXPECT_EQ(field.calls, 1 + 6 * 4);
        EXPECT_EQ(load.calls, 1 + 3 * 4);
        EXPECT_EQ(bath.calls, 4);
        load.set_force(2, 0, 0);
        sim.run(frame, 0);
        EXPECT_EQ(field.calls, 2 + 6 * 4);
        EXPECT_EQ(load.calls, 2 + 3 * 4);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 2.5);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], -0.5);
        EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), -2.5 * frame.span(kAtom_x)[0] + 0.5 * frame.span(kAtom_x)[1]);
        // The load adds its virial F (x) R once, from the endpoint.
        EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], 2 * frame.span(kAtom_x)[0]);
        for (int k = 1; k < 6; ++k)
            EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[k], 0);
    }
}

TEST(MD, RunRefusesComponentsWithoutRespaHooks)
{
    using namespace ATV;
    const auto refusal = [](auto mount) -> std::string {
        RespaForce pair(md::RespaTerm::pair);
        cpu::md::MD d;
        d.set_units("lj");
        d.set_respa(md::Respa({4}));
        d.on(md::Phase::force).add_ref(pair);
        mount(d);
        auto frame = make_trivial_frame(2);
        try
        {
            d.build();
            d.run(frame, 1);
        }
        catch (const std::invalid_argument& e)
        {
            return e.what();
        }
        return "";
    };
    using cpu::md::MD;
    const std::pair<const char*, std::string> cases[] = {
        {"nve_limit", refusal([](MD& d) { d.set_integrator(cpu::md::NVELimit(0.01, 0.1)); })},
        {"nose_hoover", refusal([](MD& d) {
             d.set_integrator(cpu::md::VelocityVerlet{0.01});
             d.set_thermostat(cpu::md::NoseHoover{1.0, 1.0, 0.01});
         })},
        {"fix_oscillating_efield", refusal([](MD& d) {
             d.set_integrator(cpu::md::VelocityVerlet{0.01});
             d.on(md::Phase::post_force).add(cpu::md::FixOscillatingEfield{1, 0, 0, 1, 0.01});
         })},
    };
    for (const auto& [name, message] : cases)
    {
        EXPECT_NE(message.find(name), std::string::npos) << message;
        EXPECT_NE(message.find("run_style respa"), std::string::npos) << name << ": " << message;
    }
}

namespace
{
// LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), metal, full, periodic.
// Same atoms, pair_style zero 3, bond_coeff 1 10 1.1, timestep 0.002,
// run_style respa 3 2 3 bond 1 pair 3, fix nve, efield and addforce below.
// fix_modify energy yes and respa as recorded (0 means omitted). Verlet
// run 0 for setup, run 4 and run 1 + run 3. Edited rows unfix the load
// and redefine it with the new vector before run 3.
struct RespaDimer
{
    int field, load, step, edited;
    double energy, bond, field_energy, load_energy;
    std::array<double, 6> x, v, f;

    void read(atv_test::Reference& in)
    {
        // thermo pe ebond f_E f_A and gather_atoms x, v, f in tag order.
        in(field, load, step, edited, energy, bond, field_energy, load_energy, x, v, f);
    }
};
} // namespace

TEST(MD, RunMatchesRespaDimerWithIndependentBiasLevels)
{
    using namespace ATV;
    const auto rows = atv_test::Reference::load<std::vector<RespaDimer>>("respa_inner_fixes");
    ASSERT_FALSE(rows.empty());
    for (const auto& row : rows)
    {
        SCOPED_TRACE(::testing::Message()
                     << row.field << "/" << row.load << " step " << row.step << " edit " << row.edited);
        for (bool split : {false, true})
        {
            if (split && (row.step != 4 || row.edited))
                continue;
            auto frame = make_trivial_frame(2);
            frame.box = cpu::Box::cubic(20);
            frame.span(kAtom_x)[0] = 8;
            frame.span(kAtom_y)[0] = 9;
            frame.span(kAtom_z)[0] = 10;
            frame.span(kAtom_x)[1] = 9.2;
            frame.span(kAtom_y)[1] = 9.3;
            frame.span(kAtom_z)[1] = 10.2;
            frame.span(kAtom_vx)[0] = 0.7;
            frame.span(kAtom_vy)[0] = -0.4;
            frame.span(kAtom_vz)[0] = 0.2;
            frame.span(kAtom_vx)[1] = -0.3;
            frame.span(kAtom_vy)[1] = 0.1;
            frame.span(kAtom_vz)[1] = -0.6;
            frame.span(kAtom_charge)[0] = 0.75;
            frame.span(kAtom_charge)[1] = -0.5;
            // Match the rounded metal mvv2e from Update::set_units.
            const double scale = 1.0364269e-4 / units::from_style("metal").kinetic_energy(1);
            for (int i = 0; i < 2; ++i)
            {
                frame.span(kAtom_type)[i] = i + 1;
                frame.span(kAtom_mass)[i] = (12 + 4 * i) * scale;
                frame.span(kAtom_image)(i, 0) = 1;
                frame.span(kAtom_image)(i, 1) = -1;
            }
            frame.rebuild_tag_index(0, 2);
            frame.add_bond(1, 2, 0);
            cpu::md::FixEfield field{0.31, -0.13, 0.23};
            cpu::md::FixAddForce load{-0.19, 0.27, 0.08, 2};
            md::Respa schedule({2, 3});
            if (row.field)
                schedule.set_level(md::RespaTerm::efield, row.field);
            if (row.load)
                schedule.set_level(md::RespaTerm::addforce, row.load);
            cpu::md::MD sim;
            sim.set_units("metal");
            sim.set_respa(schedule);
            sim.set_integrator(cpu::md::VelocityVerlet{0.002});
            sim.set_evaluator(cpu::BondHarmonic{{10}, {1.1}});
            sim.set_evaluator_ref(field);
            sim.on(md::Phase::post_force).add_ref(load, 100);
            sim.enable_profiling(ProfileLevel::off);
            sim.build();
            if (split || row.edited)
            {
                sim.run(frame, 1);
                if (row.edited)
                    load.set_force(0.12, -0.07, 0.04);
                sim.run(frame, 3);
            }
            else
            {
                sim.run(frame, row.step);
            }
            EXPECT_NEAR(frame.meta.get(kEnergy), row.energy, 1e-8 * std::abs(row.energy));
            EXPECT_NEAR(frame.meta.get(kEnergyBond), row.bond, 1e-8);
            EXPECT_NEAR(field.last_energy(), row.field_energy, 1e-8);
            EXPECT_NEAR(load.last_energy(), row.load_energy, 1e-8);
            for (int i = 0; i < 2; ++i)
            {
                int k = 3 * i;
                for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
                {
                    EXPECT_NEAR(frame.span(key)[i], row.x[k], 1e-8);
                    ++k;
                }
                k = 3 * i;
                for (const auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
                {
                    EXPECT_NEAR(frame.span(key)[i], row.v[k], 1e-8);
                    ++k;
                }
                k = 3 * i;
                for (const auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                {
                    EXPECT_NEAR(frame.span(key)[i], row.f[k], 1e-8 * std::abs(row.f[k]));
                    ++k;
                }
            }
        }
    }
}

/// One rRESPA step of a unit mass under a constant outer force and an inner
/// spring -x, against the kicks and drifts written out by hand.
TEST(MD, RunIntegratesEveryRespaLevelWithItsOwnStep)
{
    using namespace ATV;
    constexpr double dt = 0.2;
    constexpr double h = dt / 2;
    RespaForce bond(md::RespaTerm::bond);
    RespaForce pair(md::RespaTerm::pair);
    cpu::md::MD d;
    d.set_units("lj");
    d.set_respa(md::Respa({2}));
    d.set_integrator(cpu::md::VelocityVerlet{dt});
    d.on(md::Phase::force).add_ref(bond);
    d.on(md::Phase::force).add_ref(pair);
    d.build();
    auto frame = make_trivial_frame();
    frame.span(kAtom_x)[0] = 1.0;
    d.run(frame, 1);

    double x = 1.0;
    double v = 0.5 * dt * 0.5;
    for (int inner = 0; inner < 2; ++inner)
    {
        v += 0.5 * h * -x;
        x += h * v;
        v += 0.5 * h * -x;
    }
    v += 0.5 * dt * 0.5;
    EXPECT_NEAR(frame.span(kAtom_x)[0], x, 1e-14);
    EXPECT_NEAR(frame.span(kAtom_vx)[0], v, 1e-14);
    EXPECT_EQ(bond.launches, 3); // one before the first step
    EXPECT_EQ(pair.launches, 2);
}

#ifdef ATV_HAS_IO
namespace
{
/// `run 0` of tests/data/unit_styles/<style>/in.single.lmp in LAMMPS
/// 22 Jul 2025 - Update 5, printed with %.17g. The forces (atom by atom, one
/// style after another) are tests/data/reference/unit_style_forces.npy.
struct UnitStyleRow
{
    const char* style;
    double skin, gewald; // `neighbor`, `kspace_modify gewald`
    int mesh;            // 0: no charges
    double potential, kinetic, temperature;
    double pair, bond, angle, dihedral, improper; // pair: vdwl + coul + long
    std::array<double, 6> pressure;               // xx yy zz xy xz yz
    // The unit constants LAMMPS rounds: mvv2e and boltz.
    double mass_v2, boltzmann;
};

const UnitStyleRow kUnitStyles[] = {
    {"lj",
     0.3,
     1.30068,
     24,
     -94.947798302574554,
     100.33762211994153,
     1.0617737790470003,
     -110.14378156792611 + 7.4167815664340928 - 7.8911019664562581,
     15.670303665373723,
     0,
     0,
     0,
     {0.23521643077854515, 0.0079430846011020999, -0.31155627882627057, 0.25495607881329041, -0.034500539718361346,
      0.14460681043605406},
     1,
     1},
    {"real",
     2.0,
     0.391294,
     15,
     41.344455575370091,
     83.128641502479397,
     335.99923538242018,
     -14.856555069783754 + 367.10119626037687 - 373.38512533951848,
     19.954228051276225,
     21.496231631369312,
     13.845250571499834,
     7.1892294701501021,
     {-1770.7075146088371, 214.72295247441696, -547.70476470772894, -127.25860478513584, -178.28374651219718,
      -331.0270736765176},
     48.88821291 * 48.88821291,
     0.0019872067},
    {"metal",
     2.0,
     0.59233,
     24,
     -254.4736467105722,
     8.166123546045062,
     1002.791762823583,
     29.454233661159897 - 17.130982820811845 - 266.7968975509203,
     0,
     0,
     0,
     0,
     {57083.46174554741, 55604.98302773457, 53536.80253389389, -1597.7705622179128, -2565.944840141676,
      -0.22469133799141566},
     1.0364269e-4,
     8.617343e-5},
    {"si",
     1e-10,
     0,
     0,
     -1.7176401844619799e-19,
     4.6850861132537696e-20,
     72.976142309431509,
     -1.7176401844619799e-19,
     0,
     0,
     0,
     0,
     {446535091.63639385, 419572493.73805767, 401708670.20391285, 20012137.363948949, -53339043.902669728,
      -26215216.719833761},
     1,
     1.3806504e-23},
    {"electron",
     1.0,
     0,
     0,
     -0.039397269376859154,
     0.010748868520211372,
     72.9939822762904,
     -0.039397269376859154,
     0,
     0,
     0,
     0,
     {446519889.9367595, 419519034.9020973, 401786984.36930317, 19979417.742302697, -53373325.606422536,
      -26220732.96332321},
     1.06657236,
     3.16681534e-6},
};

/// Energy terms, forces, temperature and pressure of a run at step 0. They
/// agree only if every factor the engine multiplies is the selected style's.
} // namespace

TEST(MD, RunOfZeroStepsMatchesReferenceInEveryUnitStyle)
{
    using namespace ATV;
    atv_test::Reference reference("unit_style_forces");
    for (const auto& row : kUnitStyles)
    {
        SCOPED_TRACE(row.style);
        std::vector<double> forces;
        reference(forces);
#ifndef ATV_HAS_KSPACE
        if (row.mesh)
            continue;
#endif
        const auto dir = atv_test::data_path("unit_styles") / row.style;
        const auto ff = cpu::load_lammps_coeffs((dir / "system.ff").string());
        const double* sl = ff.special_lj;
        cpu::md::MD sim;
        sim.set_units(row.style);
        sim.set_threads(1);
        sim.set_neighbor(cpu::NeighborList<>{ff.pair_cut_lj, row.skin, 1, 0, false});
        if (row.mesh)
        {
#ifdef ATV_HAS_KSPACE
            const double* sc = ff.special_coul;
            auto shifted = cpu::PairLJCutCoulLong{ff.lj, row.gewald, ff.pair_cut_lj};
            shifted.set_special_bonds(sl[0], sl[1], sl[2], sc[0], sc[1], sc[2]);
            shifted.set_energy_shift(ff.energy_shift);
            sim.set_evaluator(std::move(shifted));
            sim.set_evaluator(cpu::KSpacePPPM{row.gewald, {row.mesh, row.mesh, row.mesh}, 5});
#endif
        }
        else
        {
            auto shifted2 = cpu::PairLJCut{ff.lj, ff.pair_cut_lj};
            shifted2.set_special_bonds(sl[0], sl[1], sl[2]);
            shifted2.set_energy_shift(ff.energy_shift);
            sim.set_evaluator(std::move(shifted2));
        }
        if (!ff.bond_K.empty())
            sim.set_evaluator(cpu::BondHarmonic{ff.bond_K, ff.bond_r0});
        if (!ff.angle_K.empty())
            sim.set_evaluator(cpu::AngleHarmonic{ff.angle_K, ff.angle_theta0});
        if (ff.has_charmm)
        {
            sim.set_evaluator(
                cpu::DihedralCharmm{ff.dihedral_charmm_K, ff.dihedral_charmm_n, ff.dihedral_charmm_delta});
        }
        if (ff.has_improper_cvff)
            sim.set_evaluator(cpu::ImproperCvff{ff.improper_K, ff.improper_d, ff.improper_n});
        sim.set_integrator(cpu::md::VelocityVerlet{1.0});
        sim.build();
        auto f = cpu::load_lammps_data((dir / "data.lmp").string(), row.style);
        sim.run(f, 0);

        // The reference evaluates erfc with a polynomial (error 1e-7).
        const double tol = 1e-6 * (std::abs(row.potential) + row.kinetic);
        EXPECT_NEAR(f.meta.get(kEnergy), row.potential, tol);
        EXPECT_NEAR(f.meta.get(kEnergyPair), row.pair, tol);
        EXPECT_NEAR(f.meta.get(kEnergyBond), row.bond, 1e-6 * tol);
        EXPECT_NEAR(f.meta.get(kEnergyAngle), row.angle, 1e-6 * tol);
        EXPECT_NEAR(f.meta.get(kEnergyDihedral), row.dihedral, 1e-6 * tol);
        EXPECT_NEAR(f.meta.get(kEnergyImproper), row.improper, 1e-6 * tol);

        ASSERT_EQ(forces.size(), 3u * f.nlocal());
        const auto by_size = [](double a, double b) { return std::abs(a) < std::abs(b); };
        const double largest = std::abs(*std::ranges::max_element(forces, by_size));
        const AccReal* const force[] = {f.span(kAtom_fx).data(), f.span(kAtom_fy).data(), f.span(kAtom_fz).data()};
        for (int i = 0; i < f.nlocal(); ++i)
        {
            for (int d = 0; d < 3; ++d)
                EXPECT_NEAR(force[d][i], forces[3 * f.span(kAtom_tag)[i] + d], 1e-6 * largest);
        }

        // The reference with the engine's constants instead of its rounded ones.
        const auto u = units::from_style(row.style);
        const double kinetic = row.kinetic / row.mass_v2 * u.kinetic_energy(1.0);
        EXPECT_NEAR(f.meta.get(kKinetic), kinetic, 1e-12 * kinetic);
        const double thermal_energy = 2 * f.meta.get(kKinetic) / (3 * f.nlocal() - 3);
        EXPECT_NEAR(thermal_energy * row.mass_v2 / u.kinetic_energy(1.0), row.temperature * row.boltzmann,
                    1e-10 * row.temperature * row.boltzmann);

        const double scale = std::abs(*std::ranges::max_element(row.pressure, by_size));
        for (int a = 0; a < 6; ++a)
        {
            EXPECT_NEAR((f.meta.get(kStress)[a] + f.meta.get(kStressKinetic)[a]) / f.box.volume() * u.pressure.scale(),
                        row.pressure[a], 1e-6 * (std::abs(row.pressure[a]) + scale))
                << "component " << a;
        }
    }
}
#endif // ATV_HAS_IO

// LAMMPS 2025.7.22.4.0, lj, shifted lj/cut 2.5, neighbor .3 bin check no/yes,
// fix deform 1 dir erate sign remap v flip yes, nvt/sllod temp 1 1 .1
// tchain M tloop 1 psllod no, lab v = c + Hdot*s + lodot. Each run k start 0
// stop 7 starts fresh. See test_md_sllod.py for the full deck.
// Direction x sign x links x rebuild policy x step. Columns 0..42 hold
// H, x-lo, v, image, PE, F. Columns 43..48 hold FixNH::compute_vector
// (eta then eta_dot, zero padded) read with extract_fix.
TEST(MD, RunCarriesSllodChainThroughPendingFlip)
{
    using namespace ATV;
    atv_test::Reference pins("sllod_continuation");
    std::array<std::array<double, 49>, 7> rows{};
    constexpr double dt = 1. / 512;
    for (int direction = 0; direction < 6; ++direction)
    {
        for (int sign : {-1, 1})
        {
            // (chain length, list reuse), in the same order as the pin table.
            for (const auto& [links, reuse] : {std::pair{1, false}, {1, true}, {3, false}, {3, true}})
            {
                pins(rows);
                SCOPED_TRACE(::testing::Message() << direction << ", sign " << sign << ", links " << links);
                auto f = make_trivial_frame(3);
                auto cell = f.box.cell();
                cell(1, 1) = cell(2, 2) = 8;
                double input[3][6] = {
                    {.25, .26, .25, .17, -.21, .32}, {.37, .28, .27, -.23, .11, .18}, {.60, .63, .625, .27, -.31, .16}};
                if (direction == md::kFlowYZ)
                    cell(0, 1) = .75;
                if (direction >= md::kFlowYZ)
                {
                    const int axis = direction == md::kFlowYZ ? 1 : 0;
                    const int perp = direction == md::kFlowXY ? 1 : 2;
                    cell(axis, perp) = sign * (.5 * cell(axis, axis) - 16 * dt);
                    input[2][perp] = 1 - (reuse ? .004 : .002) / 8;
                    input[2][3 + perp] = .6;
                }
                f.box.set_cell(cell);
                for (int i = 0; i < 3; ++i)
                {
                    const auto& a = input[i];
                    f.span(kAtom_x)[i] = 10 * a[0] + cell(0, 1) * a[1] + cell(0, 2) * a[2];
                    f.span(kAtom_y)[i] = 8 * a[1] + cell(1, 2) * a[2];
                    f.span(kAtom_z)[i] = 8 * a[2];
                    f.span(kAtom_vx)[i] = a[3];
                    f.span(kAtom_vy)[i] = a[4];
                    f.span(kAtom_vz)[i] = a[5];
                    f.span(kAtom_image)[3 + i] = i == 1 ? -1 : 1;
                }
                cpu::md::NvtSllod bath(1, .1, dt, sign, direction, links);
                cpu::md::MD sim;
                sim.set_units("lj");
                sim.set_neighbor(cpu::NeighborList<>{2.5, .3, 1, 0, reuse});
                sim.set_evaluator(cpu::PairLJCut{1, 1, 2.5});
                sim.set_integrator_ref(bath);
                sim.enable_profiling(ProfileLevel::off); // 240 reports stall the test when nobody reads them
                BigInt step = 0;
                for (const int count : {2, 1, 0, 1, 3})
                {
                    sim.run(f, count);
                    step += count;
                    const auto chain = bath.thermostat_chain();
                    const auto& row = rows.at(step - 1);
                    for (int j = 0; j < links; ++j)
                    {
                        const auto eta = row.at(43 + j);
                        const auto speed = row.at(43 + links + j);
                        EXPECT_NEAR(chain.eta.at(j), eta, 1e-8 * std::max(1., std::abs(eta)));
                        EXPECT_NEAR(chain.eta_dot.at(j), speed, 1e-8 * std::max(1., std::abs(speed)));
                    }
                }
            }
        }
    }
}
