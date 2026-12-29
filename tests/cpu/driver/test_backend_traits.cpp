/// @file tests/cpu/driver/test_backend_traits.cpp
/// @brief Unit tests of `backend_traits<cpu::device_tag>`
///        (cpu/driver/backend_traits.h): `node_outputs`, and the nested-driver
///        slot adapter `nested_slot` builds — the Component that stands for a
///        nested loop in its parent's Plan, forwards the node's capabilities
///        (including a `TimestepConsumer` base of the concrete node type),
///        and on `launch()` ANDs the parent slot's force / stress request into
///        the Context channel the nested plan reads, then restores the
///        caller's channel and resolution window.
///
/// The suite is `BackendTraits`: the struct is the explicit specialization
/// `backend_traits<cpu::device_tag>`, which has no plain class name of its
/// own.

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/core/plan.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/component/mover.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/driver/backend_traits.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#ifdef ATV_HAS_MC
#include "atomiverse/cpu/montecarlo/mc.h"
#endif

#include "cpu/driver/driver_test_helpers.h"

using namespace ATV;

namespace
{

/// Minimal loop over md::Phase — the parent of a nested node.
class OuterLoop : public cpu::Driver<md::Phase>
{
  protected:
    void validate_components() const override {}
};

/// Minimal loop over minimizer::Phase — a nested child with its own enum.
// NOLINTNEXTLINE(bugprone-exception-escape): the move constructor of the driver may throw
class InnerLoop : public cpu::Driver<minimizer::Phase>
{
  public:
    BigInt default_budget() const override { return 10; }

  protected:
    void validate_components() const override {}
};

/// @brief A parent MD loop whose lifecycle is opened by hand, so a test can
///        replay one phase (`Runtime::run_stage`) while the Runtime is live.
class ReplayableLoop : public cpu::Driver<md::Phase>
{
  public:
    void begin(cpu::Frame& frame) { setup_pass(frame); }
    void one_step(int s)
    {
        mutable_outer_status().reset();
        step_once(s);
    }
    void replay(md::Phase phase, int s) { this->backend_->run_stage(phase, s); }
    void finish() { teardown_pass(); }

  protected:
    void validate_components() const override {}
};

/// @brief The node shape a Gaussian method presents to an outer driver.
class MethodLoop : public cpu::Driver<scf::Phase>
{
  protected:
    void validate_components() const override {}
};

/// `Driver<scf::Phase>` plus the pure `HF` kind tag — simultaneously an
/// energy source and a nesting boundary with its OWN plan slots. `cpu::scf::RHF`
/// is this plus physics.
struct StubMethodNode final : cpu::Driver<scf::Phase>, cpu::HF
{
    void validate_components() const override {}
};

/// Records `LaunchContext::forces_requested` on every launch.
class ForcesFlagProbe final : public cpu::Component
{
  public:
    explicit ForcesFlagProbe(std::string tag) : tag_(std::move(tag)) {}
    [[nodiscard]] std::string name() const override { return tag_; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        ++launches;
        if (ctx.forces_requested)
        {
            ++true_launches;
        }
        else
        {
            ++false_launches;
        }
    }
    int launches = 0;       ///< Total launches seen.
    int true_launches = 0;  ///< Launches that requested forces.
    int false_launches = 0; ///< Launches that were energy-only.

    std::string tag_;
};

/// Counts its launches; never initializes forces.
class LaunchCounter : public cpu::Component
{
  public:
    explicit LaunchCounter(std::string label) : label_(std::move(label)) {}
    [[nodiscard]] std::string name() const override { return label_; }
    void launch(const cpu::LaunchContext& /*ctx*/) override { ++n_launch; }
    int n_launch = 0;

    std::string label_;
};

cpu::Frame two_atoms()
{
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = 0.5 * i;
        f.span(kAtom_y)[i] = 0.0;
        f.span(kAtom_z)[i] = 0.0;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_atomic_number)[i] = 1;
    }
    f.box = cpu::Box::cubic(10.0);
    return f;
}

/// A bare DriverNode whose concrete type also inherits the timestep protocol.
struct ClockNode : cpu::DriverNode, cpu::TimestepConsumer
{
    void build_on(cpu::Runtime& /*rt*/) override {}
    void destroy_on(cpu::Runtime& /*rt*/) override {}
    BigInt run_nested_erased(cpu::Context& /*ctx*/, cpu::Frame& /*f*/, BigInt /*budget*/) override
    {
        throw std::runtime_error("nested failure");
    }
    [[nodiscard]] bool timestep_required() const override { return true; }
    void set_timestep(double value) override { dt = value; }
    double dt = 0;
};

/// Records the budget it is given and returns it as its iteration count.
struct BudgetNode : cpu::DriverNode
{
    void build_on(cpu::Runtime& /*rt*/) override {}
    void destroy_on(cpu::Runtime& /*rt*/) override {}
    BigInt run_nested_erased(cpu::Context& /*ctx*/, cpu::Frame& /*f*/, BigInt budget) override
    {
        given = budget;
        return budget;
    }
    [[nodiscard]] bool provides_force() const override { return true; }
    BigInt given = 0;
};

template <typename PhaseEnum>
void fill_slots(Plan<cpu::Component>& plan)
{
    plan.slots.resize(static_cast<std::size_t>(slot_count<PhaseEnum>()));
    for (int p = 0; p < slot_count<PhaseEnum>(); ++p)
        plan.slots[static_cast<std::size_t>(p)].phase = p;
}

} // namespace

// ── The adapter and the capabilities it forwards ────────────────────────────

/// Borrowed (`add_ref`) or owned (`add`), a nested loop occupies its parent's
/// slot as a Component adapter, never as the bare `DriverNode`; a loop that
/// declares no output publishes none.
TEST(BackendTraits, NestedSlotWrapsNodeAsComponent)
{
    {
        InnerLoop inner;
        OuterLoop outer;
        outer.on(md::Phase::end_of_step).add_ref(inner);
        outer.build();
        const auto& ops = outer.plan().slots[slot_of(md::Phase::end_of_step)].ops;
        ASSERT_EQ(ops.size(), 1u);
        ASSERT_NE(ops.front().component, nullptr);
        EXPECT_EQ(dynamic_cast<cpu::DriverNode*>(ops.front().component), nullptr);
        EXPECT_FALSE(ops.front().component->provides_energy());
        EXPECT_FALSE(ops.front().component->provides_force());
    }
    {
        OuterLoop outer;
        outer.on(md::Phase::end_of_step).add(InnerLoop{}, /*order=*/0, /*budget=*/4);
        outer.build();
        const auto& ops = outer.plan().slots[slot_of(md::Phase::end_of_step)].ops;
        ASSERT_EQ(ops.size(), 1u);
        ASSERT_NE(ops.front().component, nullptr);
        EXPECT_EQ(dynamic_cast<cpu::DriverNode*>(ops.front().component), nullptr);
    }
}

/// An `HF`-tagged node answers through the tag, keeping its overrides.
TEST(BackendTraits, NodeOutputsReadsHfTagOverrides)
{
    class HfInner : public cpu::Driver<scf::Phase>, public cpu::HF
    {
      protected:
        void validate_components() const override {}
        bool provides_force() const override { return false; }
    } inner;
    OuterLoop outer;
    outer.on(md::Phase::force).add_ref(inner);
    outer.build();
    const auto& ops = outer.plan().slots[slot_of(md::Phase::force)].ops;
    ASSERT_EQ(ops.size(), 1u);
    EXPECT_TRUE(ops.front().component->provides_energy());
    EXPECT_FALSE(ops.front().component->provides_force());
}

/// The adapter asks the node on every query, so it tracks a node configured
/// after mounting; its whole-frame requirement reaches the parent's Plan.
TEST(BackendTraits, NestedSlotForwardsLiveNodeCapabilities)
{
    class ConfiguredMethod : public cpu::Driver<scf::Phase>
    {
      public:
        bool provides_energy() const override { return true; }
        bool provides_force() const override { return gradient; }
        bool requires_full_frame() const override { return true; }
        bool gradient = false;

      protected:
        void validate_components() const override {}
    } method;
    cpu::Evaluate parent;
    parent.on(evaluate::Phase::evaluate).add_ref(method);
    parent.build();
    const cpu::Component* nested = nullptr;
    for (const auto* c : parent.plan().components())
    {
        if (c->requires_full_frame())
            nested = c;
    }
    ASSERT_NE(nested, nullptr);
    EXPECT_FALSE(nested->provides_force());
    method.gradient = true;
    EXPECT_TRUE(nested->provides_force());
    EXPECT_TRUE(parent.plan().requires_full_frame);
}

/// A concrete node type that inherits `TimestepConsumer` is reached through
/// the slot's `as_timestep_consumer()` and receives the timestep.
TEST(BackendTraits, NestedSlotExposesInheritedTimestepConsumer)
{
    ClockNode node;
    auto slot = backend_traits<cpu::device_tag>::nested_slot(std::unique_ptr<ClockNode>{}, &node, 1, false, false);
    auto* clock = slot->as_timestep_consumer();
    ASSERT_NE(clock, nullptr);
    EXPECT_TRUE(clock->timestep_required());
    clock->set_timestep(0.125);
    EXPECT_DOUBLE_EQ(node.dt, 0.125);
}

// ── launch(): the force / stress request crosses the node boundary ─────────

#ifdef ATV_HAS_MC
/// A nested driver runs its OWN plan, whose slots were stamped by ITS
/// `phase_wants_forces` — `true` for every SCF stage. The outer energy-only
/// veto (MC's `energy` phase) has to ride the Context channel and AND itself
/// into the child's slots, and be restored for the outer phases after it.
/// The slot counts the nested loop's iterations (SCF cycles of an
/// electronic node) on its own profile site.
TEST(BackendTraits, NestedSlotLaunchCountsIterationsOnItsSite)
{
    cpu::Frame frame = atv_test::make_trivial_frame(2);
    MethodLoop method;
    ForcesFlagProbe probe{"probe_fock"};
    method.on(scf::Phase::fock).add_ref(probe);
    ReplayableLoop outer;
    outer.on(md::Phase::force).add_ref(method, /*order=*/0, /*budget=*/4);
    outer.build();
    outer.enable_profiling(ProfileLevel::components);
    outer.begin(frame);
    outer.one_step(0);
    outer.one_step(1);
    outer.replay(md::Phase::force, 1); // a trial replay has no running site
    outer.finish();
    const Profile& profile = outer.profile();
    std::uint64_t iterations = 0;
    for (std::size_t i = 0; i < profile.size(); ++i)
    {
        if (profile.key(static_cast<SiteId>(i)).component == "nested_driver")
            iterations += profile.metrics(static_cast<SiteId>(i))[static_cast<std::size_t>(Metric::iterations)];
    }
    EXPECT_EQ(iterations, 8u);     // two profiled steps, four iterations each
    EXPECT_EQ(probe.launches, 16); // plus the untimed setup and replay
}

TEST(BackendTraits, NestedSlotLaunchAndsForcesVetoIntoNestedPlan)
{
    struct StubMover final : cpu::Mover
    {
        [[nodiscard]] std::string name() const override { return "stub_mover"; }
        void launch(const cpu::LaunchContext& /*ctx*/) override {}
    };
    cpu::Frame frame = atv_test::make_trivial_frame(2);

    ForcesFlagProbe inner_probe{"probe_nested_fock"};
    StubMethodNode method; // the ONLY energy source (nested `HF` node)
    method.on(scf::Phase::fock).add_ref(inner_probe);

    ForcesFlagProbe outer_probe{"probe_mc_energy_outer"};
    ForcesFlagProbe end_probe{"probe_mc_end_of_step"};
    cpu::mc::MC d{/*temperature_K=*/300.0, /*seed=*/12345u};
    d.on(sampling::Phase::propose).add(StubMover{}, /*order=*/0);
    // `add_ref`'s second positional argument is `order`, the third is the
    // nested budget — the base `default_budget()` is 0, so a nested node with
    // an unspecified budget would never run its plan at all.
    d.on(sampling::Phase::energy).add_ref(method, /*order=*/0, /*budget=*/1);
    d.on(sampling::Phase::energy).add_ref(outer_probe, /*order=*/10);
    d.on(sampling::Phase::end_of_step).add_ref(end_probe, /*order=*/10);
    d.build();
    d.run(frame, /*budget=*/1);

    ASSERT_GT(inner_probe.launches, 0) << "the nested node never ran its own plan — budget wiring, not the "
                                          "flag, is what this case would be measuring";
    ASSERT_GT(outer_probe.launches, 0);
    ASSERT_GT(end_probe.launches, 0);

    EXPECT_EQ(outer_probe.true_launches, 0) << "outer MC energy slot still requested forces";
    EXPECT_EQ(inner_probe.true_launches, 0) << "the nested driver launched its own slots with forces_requested = "
                                               "true on "
                                            << inner_probe.true_launches << " of " << inner_probe.launches
                                            << " launches — the outer energy-only veto stopped at the node "
                                               "boundary";
    // The channel is saved/restored around the nested dispatch, so a LATER
    // outer phase in the same sweep is unaffected.
    EXPECT_EQ(end_probe.false_launches, 0) << "the nested dispatch left the veto set on the Context — every "
                                              "phase after it in the same sweep went energy-only";
}
#endif

/// The propagation is an AND with the outer slot, never "nested ⇒
/// energy-only": the same node under MD's force phase requests forces.
TEST(BackendTraits, NestedSlotLaunchKeepsForcesUnderForcePhase)
{
    cpu::Frame frame = atv_test::make_trivial_frame(2);

    ForcesFlagProbe inner_probe{"probe_nested_fock_md"};
    StubMethodNode method;
    method.on(scf::Phase::fock).add_ref(inner_probe);

    atv_test::StubIntegrator integrator;
    cpu::md::MD sim;
    sim.on(md::Phase::initial_integrate).add_ref(integrator);
    sim.on(md::Phase::force).add_ref(method, /*order=*/0, /*budget=*/1);
    sim.build();
    sim.run(frame, /*n_steps=*/1);

    ASSERT_GT(inner_probe.launches, 0);
    EXPECT_EQ(inner_probe.false_launches, 0) << "a nested method under MD was launched energy-only — AIMD would "
                                                "integrate on forces the method was told not to compute";
    EXPECT_EQ(inner_probe.true_launches, inner_probe.launches);
}

/// The stress veto travels independently of the force request, and is
/// restored for the outer phases after the nested replay.
TEST(BackendTraits, NestedSlotLaunchAndsStressVetoAndRestoresIt)
{
    class Probe : public cpu::Component
    {
      public:
        [[nodiscard]] std::string name() const override { return "derivative_probe"; }
        void launch(const cpu::LaunchContext& ctx) override
        {
            forces = ctx.forces_requested;
            stress = ctx.stress_requested;
        }
        bool forces = false;
        bool stress = true;
    } probe;
    Probe following;
    class ForceOnly : public ReplayableLoop
    {
        bool phase_wants_stress(md::Phase phase) const override { return phase != md::Phase::force; }
    } outer;
    MethodLoop inner;
    inner.on(scf::Phase::fock).add_ref(probe);
    outer.on(md::Phase::force).add_ref(inner, 0, 1);
    outer.on(md::Phase::post_force).add_ref(following);
    outer.build();
    auto frame = two_atoms();
    outer.begin(frame);
    outer.replay(md::Phase::force, 0);
    EXPECT_TRUE(probe.forces);
    EXPECT_FALSE(probe.stress);
    outer.replay(md::Phase::post_force, 0);
    EXPECT_TRUE(following.forces);
    EXPECT_TRUE(following.stress);
    outer.finish();
}

/// A nested MD refuses an energy-only request (it cannot integrate without
/// forces) before running anything, and the adapter hands the caller back
/// its force channel and resolution window.
TEST(BackendTraits, NestedSlotLaunchRestoresCallerStateWhenNestedMdThrows)
{
    class NestedMd : public cpu::Driver<md::Phase>
    {
        void validate_components() const override {}
    } child;
    LaunchCounter force("force");
    LaunchCounter integrate("integrate");
    child.on(md::Phase::force).add_ref(force);
    child.on(md::Phase::initial_integrate).add_ref(integrate);
    auto node = backend_traits<cpu::device_tag>::nested_slot(std::unique_ptr<NestedMd>{}, &child, 1, true, true);
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(10.0);
    Plan<cpu::Component> parent;
    parent.kind = PhaseKind::SCF;
    fill_slots<scf::Phase>(parent);
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(parent);
    runtime.set_frame(frame);
    node->build({runtime.context(), frame});
    runtime.context().exec.forces_requested = true;
    frame.begin_resolution_window(123);
    const auto before = frame.resolution_window();
    const cpu::LaunchContext request{runtime.context(), frame, 0, 0, false};
    EXPECT_THROW(node->launch(request), std::runtime_error);
    EXPECT_EQ(force.n_launch, 0);
    EXPECT_EQ(integrate.n_launch, 0);
    EXPECT_TRUE(runtime.context().exec.forces_requested);
    EXPECT_FALSE(runtime.context().exec.initializing_forces);
    const auto after = frame.resolution_window();
    EXPECT_EQ(after.active, before.active);
    EXPECT_EQ(after.budget, before.budget);
    EXPECT_EQ(after.count, before.count);
    node->destroy({runtime.context(), frame});
}

/// More steps than an `int` holds reach the nested loop and come back.
TEST(BackendTraits, NestedSlotLaunchKeepsBudgetsAboveIntRange)
{
    constexpr BigInt budget = BigInt{1} << 40;
    BudgetNode child;
    cpu::Frame frame = atv_test::make_trivial_frame(2);
    atv_test::StubIntegrator integrator;
    cpu::md::MD sim;
    sim.on(md::Phase::initial_integrate).add_ref(integrator);
    sim.on(md::Phase::force).add_ref(child, /*order=*/0, budget);
    sim.build();
    sim.run(frame, /*n_steps=*/1);
    EXPECT_EQ(child.given, budget);
}
