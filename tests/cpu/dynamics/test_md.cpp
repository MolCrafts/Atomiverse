/// @file tests/cpu/dynamics/test_md.cpp
/// @brief Unit tests of `cpu::md::MD` (cpu/dynamics/md.h): the stopping
///        rule of `run()` (budget, stop request, user criterion), the
///        categorical setters against the raw `on().add()` bindings, the
///        `set_integrator()` replace / reject discipline, and the
///        infrastructure `build()` mounts (the default per-phase plan, per-step
///        stress zeroing, the missing-neighbor-list check, no retired halo
///        ops, a nested HF method driver accepted at the force phase when HF
///        is built).

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/constraint.h"
#include "atomiverse/cpu/component/constraint_protocol.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#ifdef ATV_HAS_HF
#include "atomiverse/cpu/scf/methods.h"
#endif

#include "cpu/driver/driver_test_helpers.h"

using atv_test::make_trivial_frame;
using atv_test::NoOpForce;
using atv_test::StubForceEvaluator;
using atv_test::StubIntegrator;

namespace {

constexpr double kCutoff = 6.0;
constexpr double kEps = 0.0104;
constexpr double kSigma = 3.4;
constexpr double kSkin = 0.3;
constexpr double kDt = 1.0;
constexpr double kT = 300.0;
constexpr double kP = 0.0;

/// @brief MD subclass that snapshots the pending component multiset
/// at the moment `validate_components()` runs (i.e. *after*
/// `install_infra()` has injected canonical providers but before the
/// Plan is compiled). The snapshot lets us assert the auto-injection
/// rules through introspection rather than runtime side effects.
class IntrospectMD : public ATV::cpu::md::MD {
  public:
    mutable std::map<std::string, int> name_counts;

  protected:
    void validate_components() const override {
        for_each_pending(
            [&](const ATV::cpu::Component& c) { ++name_counts[c.name()]; });
        ATV::cpu::md::MD::validate_components();
    }
};

/// A component may REQUEST a stop. It may not declare convergence — there is no longer
/// any field it could write to do so.
struct StopAtStep : ATV::cpu::Component {
    int stop_at;
    explicit StopAtStep(int s) : stop_at(s) {}
    std::string name() const override { return "stop_at_step"; }
    void launch(const ATV::cpu::LaunchContext& ctx) override {
        if (ctx.step >= stop_at && ctx.runtime.loop.status) {
            ctx.runtime.loop.status->stop_requested = true;
            ctx.runtime.loop.status->reason = "stop-requested";
        }
    }
};

/// A user-written criterion, defined outside the library's own vocabulary. THIS is the
/// thing that was impossible before: "stop or not" was a private `if` inside a driver.
class ConvergeAtIteration : public ATV::cpu::Criterion {
  public:
    /// @brief This criterion must be satisfied for the loop to converge.
    /// @return True.
    bool contributes_to_convergence() const override { return true; }

    explicit ConvergeAtIteration(int at) : at_(at) {}
    std::string name() const override { return "converge_at_iteration"; }
    void launch(const ATV::cpu::LaunchContext&) override {} // verdict-only
    ATV::Verdict verdict(const ATV::cpu::LoopState& s) override {
        return (s.iteration >= at_) ? ATV::Verdict::Converged
                                    : ATV::Verdict::Continue;
    }

  private:
    int at_;
};

/// @brief Per-phase (phase, order, name) signature of a compiled Plan.
/// Two Plans are "Plan-equivalent" iff their signatures match exactly.
struct PlanSig {
    std::vector<std::tuple<int, std::string>> rows; // (phase, name)

    bool operator==(const PlanSig& o) const { return rows == o.rows; }
};

PlanSig signature_of(const ATV::cpu::md::MD& sim) {
    PlanSig s;
    const auto& p = sim.plan();
    for (const auto& slot : p.slots) {
        for (const auto& op : slot.ops) {
            s.rows.emplace_back(slot.phase, op.component->name());
        }
    }
    return s;
}

std::string render(const PlanSig& s) {
    std::string out;
    for (const auto& row : s.rows) {
        out += "  phase=" + std::to_string(std::get<0>(row))
               + " name=" + std::get<1>(row) + "\n";
    }
    return out;
}

class CustomEndOfStepHook : public ATV::cpu::Component {
  public:
    std::string name() const override { return "custom_eos_hook"; }
    void launch(const ATV::cpu::LaunchContext&) override {}
};

/// Constraint and charge-updater stubs for the plan scan.
class StubConstraint : public ATV::cpu::Constraint,
                       public ATV::cpu::ConstraintProvider {
  public:
    std::string name() const override { return "stub_constraint"; }
    const ATV::cpu::ConstraintProvider* as_constraint() const override {
        return this;
    }
    int n_constraints(const ATV::cpu::Context&,
                      const ATV::cpu::Frame&) const override {
        return 0;
    }
    void count_constraints_by_type(const ATV::cpu::Context&,
                                   const ATV::cpu::Frame&,
                                   std::vector<ATV::BigInt>&) const override {}
    void launch(const ATV::cpu::LaunchContext&) override {}
};

class StubCharge : public ATV::cpu::Component {
  public:
    std::string name() const override { return "stub_charge"; }
    bool updates_owned_charges() const override { return true; }
    void launch(const ATV::cpu::LaunchContext&) override {}
};

bool plan_has_name(const ATV::cpu::md::MD& sim, const char* needle) {
    std::unordered_set<std::string> names;
    for (const auto& slot : sim.plan().slots) {
        for (const auto& op : slot.ops) {
            if (op.component)
                names.insert(op.component->name());
        }
    }
    return names.count(needle) != 0;
}

/// @brief Component-name sequence of one compiled Plan phase slot.
std::vector<std::string> slot_names(const ATV::Plan<ATV::cpu::Component>& plan,
                                    std::size_t phase) {
    std::vector<std::string> names;
    for (const auto& op : plan.slots[phase].ops)
        names.push_back(op.component->name());
    return names;
}

} // namespace

// ─── run(): stopping rule ───────────────────────────────────────────

/// A) No criterion ⇒ no early exit. The budget is the only termination.
TEST(MD, RunWithoutCriterionSpendsFullBudget) {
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

TEST(MD, RunReservesHistoryForEveryBindingOfTheSameBias) {
    using namespace ATV;
    struct CountingBias : cpu::Bias {
        BigInt budget = 0;
        std::string name() const override { return "counting_bias"; }
        void reserve_history(BigInt launches) override { budget = launches; }
        void launch(const cpu::LaunchContext&) override {}
    } bias;
    StubIntegrator integ;
    cpu::md::MD d;
    d.on(md::Phase::initial_integrate).add_ref(integ);
    d.set_evaluator_ref(bias);
    d.set_evaluator_ref(bias);
    d.build();
    auto frame = make_trivial_frame();
    d.run(frame, 4);
    EXPECT_EQ(bias.budget, 8);
}

TEST(MD, RunRejectsNestedHistoryBiasBeforeStepping) {
    using namespace ATV;
    struct HistoryBias : cpu::Bias {
        std::string name() const override { return "history_bias"; }
        bool requires_md_history() const override { return true; }
        void launch(const cpu::LaunchContext&) override {
            ADD_FAILURE() << "History bias launched without a budget";
        }
    } bias;
    StubIntegrator inner_integ, outer_integ;
    StubForceEvaluator force;
    cpu::md::MD inner, outer;
    inner.on(md::Phase::initial_integrate).add_ref(inner_integ);
    inner.set_evaluator_ref(bias);
    outer.on(md::Phase::initial_integrate).add_ref(outer_integ);
    outer.on(md::Phase::force).add_ref(force);
    outer.on(md::Phase::end_of_step).add_ref(inner, 0, 5);
    outer.build();
    auto frame = make_trivial_frame();
    try {
        outer.run(frame, 1);
        FAIL() << "Expected nested history rejection";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("history_bias: use MD"),
                  std::string::npos);
    }
    EXPECT_EQ(outer_integ.step_count, 0);
}

/// B) A component that requests a stop still stops the loop.
TEST(MD, RunStopsAfterStepThatRequestsStop) {
    using namespace ATV;
    StubIntegrator integ;
    StubForceEvaluator force;
    StopAtStep stopper{/*stop_at=*/3};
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
TEST(MD, RunStopsWhenUserCriterionConverges) {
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
    EXPECT_EQ(integ.step_count, 3)
        << "iterations 0,1,2 run; the criterion halts after 2";
}

// ─── categorical setters vs raw on().add() ─────────────────────────

TEST(MD, SetIntegratorBindsVelocityVerletLikeRawAddPath) {
    using namespace ATV;
    cpu::md::MD via_setters;
    via_setters.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
    via_setters.set_neighbor(cpu::md::NeighborList<>{kCutoff, kSkin});
    via_setters.set_integrator(cpu::md::VelocityVerlet{kDt});
    via_setters.build();

    // Declared BEFORE the driver: the Plan borrows it, so it must outlive
    // `via_raw` (locals destruct in reverse declaration order).
    cpu::md::VelocityVerlet vv{kDt};

    cpu::md::MD via_raw;
    via_raw.on(md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    // set_neighbor binds at the dedicated `neighbor` phase @ -10 (the
    // LAMMPS-granular skeleton), so the raw mirror must too.
    via_raw.on(md::Phase::neighbor)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    // VelocityVerlet::default_bindings() = {initial_integrate @ 0,
    // final_integrate @ 0} — the kick-drift-kick split. BOTH, one instance.
    via_raw.on(md::Phase::initial_integrate).add_ref(vv, 0);
    via_raw.on(md::Phase::final_integrate).add_ref(vv, 0);
    via_raw.build();

    const auto sa = signature_of(via_setters);
    const auto sr = signature_of(via_raw);
    EXPECT_EQ(sa, sr) << "categorical setters:\n"
                      << render(sa) << "raw add() path:\n"
                      << render(sr);
}

TEST(MD, SetIntegratorBindsNoseHooverNHLikeRawAddPath) {
    using namespace ATV;

    cpu::md::MD via_setters;
    via_setters.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
    via_setters.set_neighbor(cpu::md::NeighborList<>{kCutoff, kSkin});
    via_setters.set_integrator(
        cpu::md::NoseHooverNH{300.0, 100.0, 0.0, 1000.0, kDt});
    via_setters.build();

    // The multi-phase component is declared before the driver that
    // borrows it.
    cpu::md::NoseHooverNH npt{300.0, 100.0, 0.0, 1000.0, kDt};

    cpu::md::MD via_raw;
    via_raw.on(md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    via_raw.on(md::Phase::neighbor)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    // NoseHooverNH::default_bindings() = {initial_integrate @ 0,
    // final_integrate @ 0, end_of_step @ -40} — the MTK half-steps plus the
    // chain/barostat bookkeeping. All three, one instance.
    via_raw.on(md::Phase::initial_integrate).add_ref(npt, 0);
    via_raw.on(md::Phase::final_integrate).add_ref(npt, 0);
    via_raw.on(md::Phase::end_of_step).add_ref(npt, -40);
    via_raw.build();

    const auto sa = signature_of(via_setters);
    const auto sr = signature_of(via_raw);
    EXPECT_EQ(sa, sr) << "categorical setters:\n"
                      << render(sa) << "raw add() path:\n"
                      << render(sr);
}

TEST(MD, OnAddPlacesCustomHookBesideSetterComponents) {
    using namespace ATV;
    cpu::md::MD sim;
    sim.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_neighbor(cpu::md::NeighborList<>{kCutoff, kSkin});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    // User-defined hook through the public escape hatch:
    sim.on(md::Phase::end_of_step).add(CustomEndOfStepHook{}, +50);
    sim.build();

    const auto sig = signature_of(sim);
    bool found = false;
    int found_phase = -1;
    for (const auto& row : sig.rows) {
        if (std::get<1>(row) == "custom_eos_hook") {
            found = true;
            found_phase = std::get<0>(row);
            break;
        }
    }
    EXPECT_TRUE(found) << "custom hook missing from compiled Plan:\n"
                       << render(sig);
    EXPECT_EQ(found_phase, ATV::slot_of(md::Phase::end_of_step));
}

// ─── set_integrator(): singular discipline ─────────────────────────

// LAMMPS `fix ID style args` with an existing ID of the same style: the new
// one replaces the old. A free atom (its partner beyond the cutoff) moves
// v·dt per step, so the dt it moved by names the integrator that ran.
TEST(MD, SetIntegratorReplacesIntegratorOfSameType) {
    ATV::cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i) {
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
    sim.set_neighbor(ATV::cpu::md::NeighborList<>{kCutoff, kSkin});
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{0.5});
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{2.0});
    sim.build();
    sim.run(frame, 3);
    for (int i = 0; i < 2; ++i) {
        const int tag = static_cast<int>(frame.span(ATV::kAtom_tag)[i]);
        EXPECT_NEAR(frame.span(ATV::kAtom_x)[i],
                    5.0 + 20.0 * (tag - 1) + 0.25 * 2.0 * 3, 1e-12);
    }
}

TEST(MD, SetIntegratorRejectsDifferentTypeAfterFirst) {
    ATV::cpu::md::MD sim;
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{kDt});
    EXPECT_THROW(sim.set_integrator(
                     ATV::cpu::md::NoseHooverNH{kT, 100.0, kP, 1000.0, kDt}),
                 std::invalid_argument);
}

// ─── build(): infrastructure mounts ────────────────────────────────

TEST(MD, BuildMountsDefaultPlanShape) {
    ATV::cpu::md::MD sim;
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{0.01});
    NoOpForce force;
    sim.set_evaluator_ref(force);
    sim.build();

    const auto& plan = sim.plan();
    ASSERT_EQ(plan.slots.size(),
              static_cast<std::size_t>(ATV::md::Phase::COUNT));
    using P = ATV::md::Phase;
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::initial_integrate)),
              (std::vector<std::string>{"velocity_verlet"}));
    EXPECT_TRUE(
        slot_names(plan, static_cast<std::size_t>(P::post_integrate)).empty());
    EXPECT_TRUE(
        slot_names(plan, static_cast<std::size_t>(P::pre_exchange)).empty());
    EXPECT_TRUE(
        slot_names(plan, static_cast<std::size_t>(P::pre_neighbor)).empty());
    EXPECT_TRUE(
        slot_names(plan, static_cast<std::size_t>(P::neighbor)).empty());
    // zero_stress is a default too: force styles accumulate the virial on
    // every force phase, and without it an unconsumed `stress` summed over
    // all steps (and was exported so by to_molpy / the recorders).
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::pre_force)),
              (std::vector<std::string>{"zero_forces", "zero_energy",
                                        "zero_stress"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::force)),
              (std::vector<std::string>{"noop_force"}));
    EXPECT_TRUE(
        slot_names(plan, static_cast<std::size_t>(P::post_force)).empty());
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::final_integrate)),
              (std::vector<std::string>{"velocity_verlet"}));
    EXPECT_EQ(
        slot_names(plan, static_cast<std::size_t>(P::end_of_step)),
        (std::vector<std::string>{"zero_kinetic", "kinetic_energy", "reduce"}));
}

// With a pair evaluator and a neighbor list the plan keeps `reduce` and
// mounts none of the retired halo / migration plugins.
TEST(MD, BuildMountsReduceWithoutHaloPluginsForNeighborList) {
    ATV::cpu::md::MD sim;
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{1.0});
    sim.set_evaluator(ATV::cpu::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_neighbor(ATV::cpu::md::NeighborList<>{kCutoff, kSkin});
    sim.build();

    EXPECT_TRUE(plan_has_name(sim, "reduce"))
        << "Reduce must stay on the MD Plan";
    for (const char* dead :
         {"halo_send", "halo_recv", "migrate", "halo_refresh_x",
          "halo_refresh_v", "halo_refresh_q", "halo_refresh"})
        EXPECT_FALSE(plan_has_name(sim, dead))
            << "dead comm plugin still on the MD Plan: " << dead;
}

TEST(MD, BuildMountsZeroStressOnceBeforeForce) {
    IntrospectMD sim;
    sim.set_evaluator(ATV::cpu::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_neighbor(ATV::cpu::md::NeighborList<>{kCutoff, kSkin});
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{kDt});
    for (int compile = 0; compile < 2; ++compile) {
        sim.name_counts.clear();
        ASSERT_NO_THROW(sim.build());
        EXPECT_EQ(sim.name_counts["zero_stress"], 1);
        for (const auto& slot : sim.plan().slots)
            for (const auto& op : slot.ops)
                if (op.component->name() == "zero_stress")
                    EXPECT_EQ(slot.phase,
                              ATV::slot_of(ATV::md::Phase::pre_force));
    }
}

// The pair virial in `stress` is the virial of the step, also when nothing
// consumes it: two-row argon frozen in place (v = 0, dt = 1e-9 fs) gives the
// same virial after one step as after three. A missing ZeroStress made it a
// running sum over the setup evaluation and every step (2× vs 4×).
TEST(MD, RunLeavesPerStepVirialInUnconsumedStress) {
    auto run = [](int steps) {
        ATV::cpu::Frame frame(10);
        for (int i = 0; i < 10; ++i) {
            frame.span(ATV::kAtom_x)[i] = 8.0 + 3.8 * (i % 5);
            frame.span(ATV::kAtom_y)[i] = 10.0 + 3.8 * (i / 5);
            frame.span(ATV::kAtom_z)[i] = 15.0;
            frame.span(ATV::kAtom_mass)[i] = 39.948;
            frame.span(ATV::kAtom_type)[i] = 18;
        }
        frame.box = ATV::cpu::Box::cubic(30.0);
        ATV::cpu::md::MD sim;
        sim.set_evaluator(ATV::cpu::PairLJCut{kEps, kSigma, kCutoff});
        sim.set_neighbor(ATV::cpu::md::NeighborList<>{kCutoff, kSkin});
        sim.set_integrator(ATV::cpu::md::VelocityVerlet{1e-9});
        sim.build();
        sim.run(frame, steps);
        return frame.meta.get(ATV::kStress);
    };
    const auto one = run(1);
    const auto three = run(3);
    ASSERT_NE(one[0], 0.0) << "the LJ rows must produce a virial";
    for (int c = 0; c < 6; ++c)
        EXPECT_NEAR(three[c], one[c], 1e-12 + 1e-9 * std::abs(one[c]))
            << "stress[" << c << "]";
}

TEST(MD, BuildRejectsPairEvaluatorWithoutNeighborList) {
    ATV::cpu::md::MD sim;
    sim.set_evaluator(ATV::cpu::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{kDt});
    // No set_neighbor → install_infra throws naming the offending evaluator.
    try {
        sim.build();
        FAIL() << "expected throw — pair evaluator registered without "
                  "set_neighbor";
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("neighbor"), std::string::npos) << msg;
        EXPECT_NE(msg.find("lj"), std::string::npos) << msg;
    }
}

TEST(MD, BuildAcceptsPairEvaluatorWithNeighborList) {
    ATV::cpu::md::MD sim;
    sim.set_evaluator(ATV::cpu::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_neighbor(ATV::cpu::md::NeighborList<>{kCutoff, kSkin});
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{kDt});
    EXPECT_NO_THROW(sim.build());
}

// Constraint and charge-updater ghost refresh is owned by the plugin packer
// (`forward_comm(*this)` / `ChargePacker`), not by a plan op.
TEST(MD, BuildAddsNoHaloRefreshOpForConstraintOrChargeUpdater) {
    using namespace ATV;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{1.0});
    sim.set_evaluator(cpu::PairLJCut{0.0103, 3.4, 2.5});
    sim.set_neighbor(cpu::md::NeighborList<>{2.5, 0.3});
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
TEST(MD, BuildAcceptsNestedRhfMethodDriverAtForcePhase) {
    using namespace ATV;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{0.5});
    sim.on(md::Phase::force).add(cpu::scf::RHF{cpu::scf::BasisSet::STO3G});
    EXPECT_NO_THROW(sim.build());
}
#endif

TEST(MD, SetRespaStoresValidatedLevelSchedule) {
    ATV::cpu::md::MD driver;
    EXPECT_EQ(driver.respa(), nullptr);
    driver.set_respa(ATV::md::Respa({4}));
    ASSERT_NE(driver.respa(), nullptr);
    EXPECT_EQ(driver.respa()->loop(0), 4);
    ATV::md::Respa invalid({4});
    invalid.set_level(ATV::md::RespaTerm::bond, 2)
        .set_level(ATV::md::RespaTerm::pair, 1);
    EXPECT_THROW(driver.set_respa(invalid), std::invalid_argument);
    EXPECT_EQ(driver.respa()->loop(0), 4);
}
