/// @file tests/cpu/driver/test_runtime.cpp
/// @brief Unit tests of `cpu::Runtime` (cpu/driver/runtime.h, runtime.cpp):
///        component lifetime across plans (`build_components`, `build_plan`,
///        `destroy_plan`, `destroy_components`), live plan loading and the
///        ghost contract and neighbor-list views it refolds (`load`,
///        `ScopedPlan`), host-input refresh (`refresh_external_inputs`),
///        frame binding and its tag-index need (`set_frame`), the per-launch
///        resolution window,
///        initial forces (`prepare_run`), and the LAMMPS Verlet / linear
///        communication around the force slot (`step`, `step_stage`,
///        `run_stage`, `step_plan`) on `ctx.md.comm`, and the profile sites
///        a nested plan records (`step_plan`).
///
/// Most tests drive a raw Runtime over a hand-built Plan. Where a test runs
/// a preset (`MD`) or a bare `Driver<>` subclass, the preset is only the
/// vehicle: the asserted behaviour is the Runtime's.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/asynchronous/async_consumer.h"
#include "atomiverse/cpu/asynchronous/capture_buffer.h"
#include "atomiverse/cpu/communication/comm.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/dynamics/atom_sort.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#if defined(ATV_HAS_MD) && defined(ATV_HAS_PATH)
#include "atomiverse/cpu/bias/abf.h"
#endif
#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/pair_coul_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#endif
#ifdef ATV_HAS_MD
#include "atomiverse/cpu/dynamics/init.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#endif
#ifdef ATV_HAS_MINIMIZER
#include "atomiverse/cpu/minimize/lbfgs.h"
#endif
#ifdef ATV_HAS_NEIGHBOR
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#endif

#include "cpu/driver/driver_test_helpers.h"
#ifdef ATV_HAS_MINIMIZER
#include "cpu/minimize/optimizer_test_helpers.h"
#endif

using namespace ATV;

namespace
{

// ── Lifecycle probes ────────────────────────────────────────────────────────

/// Observer that records destroy() into a counter it does not own.
class DestroyCounter : public cpu::Component
{
  public:
    explicit DestroyCounter(int& destroys) : destroys_(destroys) {}
    [[nodiscard]] std::string name() const override { return "destroy_counter"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
    void destroy(const cpu::DestroyContext& /*ctx*/) override { ++destroys_; }

  private:
    int& destroys_;
};

class RuntimeLifecycleProbe : public cpu::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "runtime_lifecycle_probe"; }
    void build(const cpu::BuildContext& /*ctx*/) override
    {
        if (fail_build)
            throw std::runtime_error("build failed");
        ++builds;
    }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
    void destroy(const cpu::DestroyContext& /*ctx*/) override { ++destroys; }
    int builds = 0;
    int destroys = 0;
    bool fail_build = false;
};

class LifecycleProbe : public cpu::Component
{
  public:
    explicit LifecycleProbe(std::string label) : label_(std::move(label)) {}
    [[nodiscard]] std::string name() const override { return label_; }
    void build(const cpu::BuildContext& /*ctx*/) override { ++builds; }
    void launch(const cpu::LaunchContext& /*ctx*/) override
    {
        ++launches;
        if (action)
            action();
    }
    void destroy(const cpu::DestroyContext& /*ctx*/) override { ++destroys; }
    [[nodiscard]] int frequency() const override { return cadence; }
    std::function<void()> action;
    int builds = 0, launches = 0, destroys = 0, cadence = 0;

    std::string label_;
};

/// Potential whose ghost declaration (none / charges / an invalid column) and
/// whole-frame requirement are switchable.
class LiveProbe : public cpu::Potential
{
  public:
    [[nodiscard]] std::string name() const override { return "live_probe"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override { ++launches; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr GhostField fields[] = {GhostField::read_stable(kAtom_charge, "live_probe")};
        static constexpr GhostField invalid[] = {
            GhostField::read_stable("missing", ColDType::Storage, 1, "live_probe")};
        if (missing)
            return invalid;
        return charges ? std::span<const GhostField>(fields) : std::span<const GhostField>{};
    }
    [[nodiscard]] bool requires_full_frame() const override { return full_frame; }
    bool full_frame = false;
    bool charges = false;
    bool missing = false;
    int launches = 0;
};

// ── Host-input probes ───────────────────────────────────────────────────────

#ifdef ATV_HAS_MD
cpu::Frame inputs()
{
    cpu::Frame frame(3);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_type)[i] = 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = i + .5;
    }
    return frame;
}
#endif

struct InputForce : cpu::Potential
{
    int builds = 0, invalidations = 0, initial_calls = 0;
    cpu::Runtime* runtime = nullptr;
    [[nodiscard]] std::string name() const override { return "input_force"; }
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    void build(const cpu::BuildContext& ctx) override
    {
        ++builds;
        runtime = ctx.runtime.exec.runtime;
    }
    void invalidate_inputs(InputChange /*unused*/, const cpu::BuildContext& /*unused*/) override { ++invalidations; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        EXPECT_EQ(ctx.runtime.exec.runtime, runtime);
        initial_calls += static_cast<int>(ctx.runtime.exec.initializing_forces);
        for (int i = 0; i < ctx.frame.nlocal(); ++i)
            ctx.frame.span(kAtom_fx)[i] = -ctx.frame.span(kAtom_x)[i];
    }
};

struct UnknownCache : cpu::Component
{
    [[nodiscard]] std::string name() const override { return "unknown_cache"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
};

struct ThrowingInputCache : cpu::Component
{
    bool fail = false;
    [[nodiscard]] std::string name() const override { return "throwing_input_cache"; }
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    void invalidate_inputs(InputChange /*unused*/, const cpu::BuildContext& /*unused*/) override
    {
        if (fail)
            throw std::runtime_error("input cache refresh failed");
    }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
};

// ── Communication spies (LAMMPS Verlet::run comm on ctx.md.comm) ───────────

class SpyComm : public cpu::Comm
{
  public:
    int n_setup = 0;
    int n_forward = 0;
    int n_reverse = 0;
    int n_exchange = 0;
    int n_borders = 0;
    double ghost_cutoff = 0;
    std::vector<std::string>* log = nullptr;

    void setup(const cpu::LaunchContext& /*ctx*/) override { ++n_setup; }
    void forward_comm(const cpu::LaunchContext& /*ctx*/) override
    {
        ++n_forward;
        if (log)
            log->emplace_back("forward");
    }
    void reverse_comm(const cpu::LaunchContext& /*ctx*/) override
    {
        ++n_reverse;
        if (log)
            log->emplace_back("reverse");
    }
    void exchange(const cpu::LaunchContext& /*ctx*/) override
    {
        ++n_exchange;
        if (log)
            log->emplace_back("exchange");
    }
    void borders(const cpu::LaunchContext& /*ctx*/) override
    {
        ++n_borders;
        if (log)
            log->emplace_back("borders");
    }
    void forward_comm(cpu::Packer& /*packer*/) override {}
    void reverse_comm(cpu::ReversePacker& /*packer*/) override {}
    void set_ghost_cutoff(double reach) override { ghost_cutoff = reach; }

    /// Forget the calls made so far (the setup's), keeping the log binding.
    void reset() { n_setup = n_forward = n_reverse = n_exchange = n_borders = 0; }
};

class SpyNeighbor : public cpu::Component, public cpu::NeighborProvider
{
  public:
    int n_decide = 0;
    int n_launch = 0;
    int delay = 10;
    double reach = 0;
    const cpu::PairList* published = nullptr;
    [[nodiscard]] std::string name() const override { return "spy_neighbor"; }
    [[nodiscard]] bool verlet_engine() const override { return true; }
    NeighborProvider* neighbor_provider() override { return this; }
    [[nodiscard]] const NeighborProvider* as_neighbor_provider() const override { return this; }
    void forbid_row_reordering() override {}
    [[nodiscard]] double supported_cutoff() const override { return std::min(2.5, reach); }
    [[nodiscard]] double neighbor_reach() const override { return reach; }
    bool decide_reneighbor(cpu::Context& /*rt*/, cpu::Frame& /*frame*/, bool /*md_cadence*/) override
    {
        ++n_decide;
        return n_decide >= delay;
    }
    void launch(const cpu::LaunchContext& ctx) override
    {
        ++n_launch;
        if (published)
            ctx.runtime.md.pair_list = published;
    }
};

class EngineStub : public cpu::Component
{
  public:
    int n_launch = 0;
    [[nodiscard]] std::string name() const override { return "engine_stub"; }
    [[nodiscard]] bool verlet_engine() const override { return true; }
    void launch(const cpu::LaunchContext& /*ctx*/) override { ++n_launch; }
};

class Hook : public cpu::Component
{
  public:
    int n_launch = 0;
    std::vector<std::string>* log = nullptr;
    std::string label = "hook";
    bool initialize = false;
    bool fail = false;
    bool saw_initializing = false;
    std::function<void(const cpu::LaunchContext&)> action;
    [[nodiscard]] std::string name() const override { return label; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        ++n_launch;
        saw_initializing = ctx.runtime.exec.initializing_forces;
        if (log)
            log->push_back(label);
        if (fail)
            throw std::runtime_error("hook failure");
        if (action)
            action(ctx);
    }
    void initialize_forces(const cpu::LaunchContext& ctx) override
    {
        if (initialize)
            launch(ctx);
    }
};

class CutoffConsumer : public cpu::Component, public cpu::NeighborConsumer
{
  public:
    double cutoff = 2.7;
    [[nodiscard]] std::string name() const override { return "cutoff_consumer"; }
    [[nodiscard]] const cpu::NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff; }
    // Halo width is a different contract; a wider halo cannot repair the CSR.
    [[nodiscard]] AccReal halo_cutoff() const override { return 5; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
};

/// Records that it was launched, and whether as part of initial forces.
class PreparationProbe : public cpu::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "preparation_probe"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        ++calls;
        initializing = ctx.runtime.exec.initializing_forces;
    }
    int calls = 0;
    bool initializing = false;
};

// ── Bare loop nodes (vehicles for nested plans) ─────────────────────────────

/// A sampling loop whose live run is opened by hand.
class LiveLoop : public cpu::Driver<sampling::Phase>
{
  public:
    void validate_components() const override {}
    using Driver::begin_run_;
    using Driver::flush_live_;
    cpu::Runtime& runtime() { return *this->backend_; }
};

/// @brief A parent MD loop whose lifecycle is opened by hand, so a test can
///        call the backend's `run_stage` replay while the Runtime is live.
///
/// `teardown_pass()` nulls the Runtime's frame and plan, so the replay path
/// (`Runtime::run_slot_`, reached through `run_stage`) is only reachable
/// between `begin()` and `finish()` — which is exactly where its in-tree
/// callers sit: `Minimize`'s line-search `reeval_forces` handle and
/// `PathDriver`'s per-replica force pass.
class ReplayableLoop : public cpu::Driver<md::Phase>
{
  public:
    void begin(cpu::Frame& frame) { setup_pass(frame); }
    void one_step(int s)
    {
        mutable_outer_status().reset();
        step_once(s);
    }
    /// @brief Replay every binding of one phase.
    void replay(md::Phase phase, int s) { this->backend_->run_stage(phase, s); }
    void finish() { teardown_pass(); }

  protected:
    void validate_components() const override {}
};

/// @brief The node shape a concrete Gaussian method presents to an outer
///        driver: a `Driver<scf::Phase>` with its own phase enum.
class MethodLoop : public cpu::Driver<scf::Phase>
{
  protected:
    void validate_components() const override {}
};

/// A force term that resolves its own atoms by tag and owns no topology —
/// the `FixSettle` shape, reduced to the one declaration under test.
class TagNamingPotential : public cpu::Potential
{
  public:
    explicit TagNamingPotential(bool declares) : declares_(declares) {}
    [[nodiscard]] std::string name() const override { return "tag_naming"; }
    [[nodiscard]] bool requires_tag_index() const override { return declares_; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::evaluate::Phase::evaluate, 0)};
    }
    void launch(const cpu::LaunchContext& ctx) override { ctx.frame.meta.get(kEnergy) += 0.0; }

  private:
    bool declares_;
};

/// @brief A component that breaks the resolve-once rule on purpose: resolves a key
///        per "atom" inside its loop. Kind is Potential so Evaluate accepts it.
class KeyLookupInALoop : public cpu::Potential
{
  public:
    [[nodiscard]] std::string name() const override { return "key_lookup_in_a_loop"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        double acc = 0.0;
        for (int i = 0; i < 100; ++i)
        {
            auto x = ctx.frame.span(kAtom_x); // WRONG: inside the loop
            acc += x[0];
        }
        ctx.frame.meta.get(ATV::kEnergy) = acc;
    }
};

// ── Frames and hand-built plans ─────────────────────────────────────────────

cpu::Frame one_atom()
{
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = 1.0;
    f.span(kAtom_y)[0] = 1.0;
    f.span(kAtom_z)[0] = 1.0;
    f.span(kAtom_mass)[0] = 1.0;
    f.box = cpu::Box::cubic(10.0);
    return f;
}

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

/// Two tagged atoms with no bonded topology, tag index already built.
cpu::Frame two_tagged_atoms()
{
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = 1.0 * i;
        f.span(kAtom_y)[i] = 0.0;
        f.span(kAtom_z)[i] = 0.0;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::cubic(10.0);
    f.rebuild_tag_index(0, 2);
    return f;
}

template <typename PhaseEnum>
void fill_slots(Plan<cpu::Component>& plan)
{
    plan.slots.resize(static_cast<std::size_t>(slot_count<PhaseEnum>()));
    for (int p = 0; p < slot_count<PhaseEnum>(); ++p)
        plan.slots[static_cast<std::size_t>(p)].phase = p;
}

template <typename PhaseEnum>
void add_op(Plan<cpu::Component>& plan, PhaseEnum phase, cpu::Component& c)
{
    Operation<cpu::Component> op;
    op.component = &c;
    plan.slots[static_cast<std::size_t>(slot_of(phase))].ops.push_back(op);
}

Plan<cpu::Component> md_plan(cpu::Component& neigh, cpu::Component& hook, cpu::Component* engine = nullptr)
{
    Plan<cpu::Component> plan;
    plan.kind = PhaseKind::MD;
    fill_slots<md::Phase>(plan);
    add_op(plan, md::Phase::neighbor, neigh);
    add_op(plan, md::Phase::end_of_step, hook);
    if (engine)
    {
        add_op(plan, md::Phase::pre_exchange, *engine);
        add_op(plan, md::Phase::pre_neighbor, *engine);
        add_op(plan, md::Phase::post_force, *engine);
    }
    return plan;
}

void bind_spy(cpu::Runtime& rt, SpyComm& spy) { rt.context().md.comm = &spy; }

} // namespace

// ════ Component lifetime ═══════════════════════════════════════════════════

TEST(Runtime, BuildComponentsBuildsSharedObjectOnce)
{
    RuntimeLifecycleProbe probe;
    PlanBuilder<cpu::Component> builder;
    builder.add({0, 0, &probe});
    builder.add({1, 0, &probe});
    const auto plan = builder.build(2);
    cpu::Frame frame(2);
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(plan);
    runtime.set_frame(frame);
    runtime.build_components();
    EXPECT_EQ(probe.builds, 1);
    runtime.destroy_components();
    EXPECT_EQ(probe.destroys, 1);
}

TEST(Runtime, DestroyPlanDestroysObjectWithItsLastPlan)
{
    RuntimeLifecycleProbe probe;
    PlanBuilder<cpu::Component> builder;
    builder.add({0, 0, &probe});
    const auto plan = builder.build(1);
    cpu::Frame frame(2);
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(plan);
    runtime.set_frame(frame);
    runtime.build_plan(plan);
    runtime.build_plan(plan);
    EXPECT_EQ(probe.builds, 1);
    runtime.destroy_plan(plan);
    EXPECT_EQ(probe.destroys, 0);
    runtime.destroy_plan(plan);
    EXPECT_EQ(probe.destroys, 1);
}

TEST(Runtime, PrepareRunRejectsUnboundRuntime)
{
    cpu::Runtime runtime;
    EXPECT_THROW(runtime.prepare_run(), std::logic_error);
}

#ifdef ATV_HAS_POTENTIALS
TEST(Runtime, BuildPlanChecksWeightedEndpointOwnership)
{
    cpu::Frame frame(4);
    frame.rebuild_tag_index(0, 4);
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_type)[i] = 0;
        if (i)
            frame.add_bond(i - 1, i, 0);
    }
    frame.add_dihedral(0, 1, 2, 3, 0);
    cpu::DihedralCharmm half({0}, {1}, {0}, {.5}, {{0, 0, 1, 1}});
    cpu::DihedralCharmm full({0}, {1}, {0}, {1}, {{0, 0, 1, 1}});
    auto check = [&](cpu::Component& first, cpu::Component& other, int copies = 1) {
        PlanBuilder<cpu::Component> builder;
        builder.add({0, 0, &first});
        for (int i = 1; i <= copies; ++i)
            builder.add({0, i, &other});
        auto plan = builder.build(1);
        cpu::Runtime runtime;
        runtime.init();
        runtime.load(plan);
        runtime.set_frame(frame);
        runtime.build_plan(plan);
        runtime.destroy_plan(plan);
    };
    cpu::PairLJCut lj(1, 1, 3);
    cpu::PairCoulCut coul(3);
    EXPECT_THROW(check(half, lj), std::invalid_argument);
    EXPECT_THROW(check(half, coul), std::invalid_argument);
    lj.set_special_bonds(0, 0, 0);
    EXPECT_THROW(check(half, lj), std::invalid_argument);
    frame.build_special_list();
    EXPECT_NO_THROW(check(half, lj));
    coul.set_special_bonds(0, 0, 0);
    EXPECT_NO_THROW(check(half, coul));
    coul.set_coulomb_constant(2);
    EXPECT_THROW(check(half, coul), std::invalid_argument);
    EXPECT_THROW(check(half, full), std::invalid_argument);
    EXPECT_THROW(check(full, full), std::invalid_argument);
    cpu::DihedralCharmm ninth({0}, {1}, {0}, {1.0 / 9}, {{0, 0, 1, 1}});
    EXPECT_NO_THROW(check(ninth, ninth, 8));
    cpu::DihedralCharmm above({0}, {1}, {0}, {std::nextafter(1.0 / 9, 1.0)}, {{0, 0, 1, 1}});
    EXPECT_THROW(check(above, above, 8), std::invalid_argument);
    auto counts = frame.span(kAtom_nspecial);
    const int end = counts(3, 2);
    counts(3, 2) = counts(3, 1);
    EXPECT_THROW(check(half, lj), std::invalid_argument);
    counts(3, 2) = end;
    frame.span(kAtom_type)[3] = 1;
    EXPECT_THROW(check(half, lj), std::invalid_argument);
    frame.span(kAtom_type)[3] = 0;
    frame.add_dihedral(3, 2, 1, 0, 0);
    EXPECT_NO_THROW(check(half, lj));
    frame.add_bond(0, 2, 0);
    EXPECT_THROW(check(half, lj), std::invalid_argument);
}
#endif

#if defined(ATV_HAS_MD) && defined(ATV_HAS_PATH)
TEST(Runtime, BuildPlanRejectsABFInThePhysicalForceSlot)
{
    cpu::bias::ABF bias{cpu::bias::DistanceCV{1, 2}, 0, 5, 1, 1, 1};
    PlanBuilder<cpu::Component> builder;
    builder.add({slot_of(md::Phase::force), 0, &bias});
    auto plan = builder.build(slot_of(md::Phase::COUNT));
    plan.kind = PhaseKind::MD;
    cpu::Frame frame(2);
    frame.span(kAtom_tag)[0] = 1;
    frame.span(kAtom_tag)[1] = 2;
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(plan);
    runtime.set_frame(frame);
    EXPECT_THROW(runtime.build_plan(plan), std::invalid_argument);
}
#endif

TEST(Runtime, BuildPlanReleasesEarlierObjectsOnFailure)
{
    RuntimeLifecycleProbe first;
    RuntimeLifecycleProbe failing;
    failing.fail_build = true;
    PlanBuilder<cpu::Component> builder;
    builder.add({0, 0, &first});
    builder.add({0, 1, &failing});
    const auto plan = builder.build(1);
    cpu::Frame frame(2);
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(plan);
    runtime.set_frame(frame);
    EXPECT_THROW(runtime.build_plan(plan), std::runtime_error);
    EXPECT_EQ(first.builds, 1);
    EXPECT_EQ(first.destroys, 1);
    failing.fail_build = false;
    runtime.build_plan(plan);
    EXPECT_EQ(first.builds, 2);
    runtime.destroy_plan(plan);
    EXPECT_EQ(first.destroys, 2);
}

TEST(Runtime, DestroyPlanUnsubscribesAndFinalizesAsyncConsumer)
{
    class Observer : public cpu::AsyncConsumer
    {
      public:
        [[nodiscard]] std::string name() const override { return "async_lifetime"; }
        [[nodiscard]] CaptureColumns capture_columns() const override { return {}; }
        void on_snapshot(const cpu::FrameSnapshot& /*snap*/) override {}
        void finalize() override { ++finalized; }
        int finalized = 0;
    } observer;
    PlanBuilder<cpu::Component> builder;
    builder.add({0, 0, &observer});
    const auto plan = builder.build(1);
    cpu::Frame frame(2);
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(plan);
    runtime.set_frame(frame);
    runtime.build_plan(plan);
    auto* buffer = runtime.context().capture.buffer;
    ASSERT_EQ(buffer, &runtime.capture());
    EXPECT_TRUE(buffer->has_consumers());
    runtime.destroy_plan(plan);
    EXPECT_FALSE(buffer->has_consumers());
    EXPECT_EQ(observer.finalized, 1);
    runtime.shutdown();
    EXPECT_EQ(observer.finalized, 1);
}

#ifdef ATV_HAS_MD
TEST(Runtime, DestroyComponentsDestroysLiveBorrowedComponentOnce)
{
    int destroys = 0;
    DestroyCounter counter(destroys);
    {
        cpu::md::MD sim;
        atv_test::StubIntegrator integ;
        atv_test::StubProbeForce force;
        sim.on(md::Phase::initial_integrate).add_ref(integ);
        sim.on(md::Phase::force).add_ref(force);
        sim.on(md::Phase::end_of_step).add_ref(counter);
        sim.build();
        auto frame = atv_test::make_trivial_frame();
        sim.run(frame, 1);
        EXPECT_EQ(destroys, 0); // continuable run: destroy deferred to ~MD
    }
    EXPECT_EQ(destroys, 1);
}

TEST(Runtime, DestroyComponentsSkipsBorrowedComponentDestroyedFirst)
{
    int destroys = 0;
    atv_test::StubIntegrator integ;
    atv_test::StubProbeForce force;
    auto frame = atv_test::make_trivial_frame();
    {
        cpu::md::MD sim;
        auto counter = std::make_unique<DestroyCounter>(destroys);
        sim.on(md::Phase::initial_integrate).add_ref(integ);
        sim.on(md::Phase::force).add_ref(force);
        sim.on(md::Phase::end_of_step).add_ref(*counter);
        sim.build();
        sim.run(frame, 1);
        counter.reset(); // the borrowed object dies first
        // ~MD must not dereference it (destroy() or nested_node()).
    }
    EXPECT_EQ(destroys, 0);
}
#endif

// ════ Live plans and the ghost contract ════════════════════════════════════

TEST(Runtime, LoadRefoldsGhostContractOfLivePlan)
{
    LiveProbe first;
    LiveProbe added;
    added.charges = true;
    PlanBuilder<cpu::Component> original;
    PlanBuilder<cpu::Component> addition;
    PlanBuilder<cpu::Component> combined;
    original.add({0, 0, &first});
    addition.add({0, 0, &added});
    combined.add({0, 0, &first});
    combined.add({0, 1, &added});
    const auto initial = original.build(1);
    const auto extra = addition.build(1);
    const auto expanded = combined.build(1);
    cpu::Frame frame(2);
    cpu::Runtime runtime;
    runtime.enable_profiling(ProfileLevel::components);
    runtime.init();
    runtime.load(initial);
    runtime.set_frame(frame);
    runtime.build_components();
    ASSERT_FALSE(runtime.context().md.ghost->contains(kAtom_charge.key));
    runtime.build_plan(extra);
    runtime.load(expanded);
    EXPECT_TRUE(runtime.context().md.ghost->contains(kAtom_charge.key));
    // The profile sites follow the new plan too.
    EXPECT_NO_THROW(runtime.step(1));
    runtime.destroy_plan(extra);
    runtime.load(initial);
    EXPECT_FALSE(runtime.context().md.ghost->contains(kAtom_charge.key));
    runtime.destroy_components();
}

TEST(Runtime, StepRejectsPlanWhoseLoadRefreshFailed)
{
    LiveProbe first;
    LiveProbe added;
    added.missing = true;
    PlanBuilder<cpu::Component> original;
    PlanBuilder<cpu::Component> addition;
    PlanBuilder<cpu::Component> combined;
    original.add({0, 0, &first});
    addition.add({0, 0, &added});
    combined.add({0, 0, &first});
    combined.add({0, 1, &added});
    const auto initial = original.build(1);
    const auto extra = addition.build(1);
    const auto expanded = combined.build(1);
    cpu::Frame frame(2);
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(initial);
    runtime.set_frame(frame);
    runtime.build_components();
    runtime.build_plan(extra);
    EXPECT_THROW(runtime.load(expanded), std::runtime_error);
    EXPECT_THROW(runtime.step(1), std::runtime_error);
    EXPECT_EQ(first.launches, 0);
    EXPECT_EQ(added.launches, 0);
    runtime.destroy_plan(extra);
    runtime.load(initial);
    runtime.destroy_components();
}

TEST(Runtime, ScopedPlanIsolatesSiblingContracts)
{
    using P = sampling::Phase;
    cpu::Frame frame(1);
    LiveProbe valid;
    LiveProbe invalid;
    valid.charges = true;
    invalid.missing = true;
    cpu::Evaluate first;
    cpu::Evaluate second;
    first.set_evaluator_ref(valid);
    second.set_evaluator_ref(invalid);
    LiveLoop parent;
    parent.on(P::energy).add_ref(first, 0, 0).add_ref(second, 1, 0);
    parent.build();
    ASSERT_NO_THROW(parent.begin_run_(frame));
    EXPECT_FALSE(parent.runtime().context().md.ghost->contains(kAtom_charge.key));
    {
        cpu::Runtime::ScopedPlan active(parent.runtime(), first.plan());
        EXPECT_TRUE(parent.runtime().context().md.ghost->contains(kAtom_charge.key));
    }
    EXPECT_THROW((cpu::Runtime::ScopedPlan(parent.runtime(), second.plan())), std::runtime_error);
    parent.flush_live_();
}

TEST(Runtime, BuildComponentsFoldsNestedGhostDeclarations)
{
    class GhostProbe : public cpu::Component
    {
      public:
        [[nodiscard]] std::string name() const override { return "nested_ghost_probe"; }
        void launch(const cpu::LaunchContext& /*ctx*/) override {}
        [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
        {
            static constexpr GhostField fields[] = {GhostField::read_each_step(kAtom_charge, "nested_ghost_probe")};
            return fields;
        }
    } probe;
    MethodLoop child;
    child.on(scf::Phase::check).add_ref(probe);
    ReplayableLoop parent;
    parent.on(md::Phase::force).add_ref(child, 0, 1);
    parent.build();
    auto frame = two_atoms();
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(parent.plan());
    runtime.set_frame(frame);
    runtime.build_components();
    const auto* field = runtime.context().md.ghost->find(kAtom_charge.key);
    ASSERT_NE(field, nullptr);
    EXPECT_EQ(field->freshness, Freshness::step);
    runtime.destroy_components();
}

#ifdef ATV_HAS_MPI
TEST(Runtime, SetFrameRejectsWholeSystemComponentBeforePartitioning)
{
    LiveProbe evaluator;
    evaluator.full_frame = true;
    PlanBuilder<cpu::Component> builder;
    builder.add({0, 0, &evaluator});
    const auto plan = builder.build(1);
    cpu::Frame frame(2);
    frame.span(kAtom_x)[0] = -0.1;
    cpu::md::mpi::DomainDecomposition spatial;
    // Only query the borrowed communicator token; no MPI operation is called.
    spatial.cart_comm = MPI_COMM_SELF;
    cpu::Runtime runtime;
    runtime.load(plan);
    runtime.context().mpi_size = 2;
    runtime.context().md.dd = &spatial;
    EXPECT_THROW(runtime.set_frame(frame), std::runtime_error);
    EXPECT_EQ(frame.nlocal(), 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], -0.1);
    spatial.cart_comm = MPI_COMM_NULL;
    EXPECT_NO_THROW(runtime.set_frame(frame));
}
#endif

/// `set_frame` hands the components' tag-index need to the domain: a
/// declaring component keeps the index alive across a run, on a frame with no
/// bonded topology at all. The release policy itself is DomainRuntime's
/// (cpu/communication/test_domain_runtime.cpp). Evaluate is the vehicle.
TEST(Runtime, SetFrameKeepsTagIndexForDeclaringComponent)
{
    cpu::Frame f = two_tagged_atoms();
    ASSERT_FALSE(f.has_bonded());

    cpu::Evaluate eval;
    eval.set_evaluator(TagNamingPotential{true});
    eval.build();
    eval.run(f);

    const auto& index = f.meta.get(cpu::kTagIndex);
    ASSERT_EQ(index.size(), 2u);
    EXPECT_EQ(index.at(f.span(kAtom_tag)[1]), 1);
}

// ════ Host-input refresh ═══════════════════════════════════════════════════

#ifdef ATV_HAS_MD
TEST(Runtime, RefreshExternalInputsReseedsForcesWithoutRebuilding)
{
    auto frame = inputs();
    InputForce force;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{.01});
    sim.on(md::Phase::force).add_ref(force);
    sim.build();
    sim.run(frame, 0);
    EXPECT_EQ(force.initial_calls, 1);
    frame.span(kAtom_x)[0] = 3;
    frame.span(kAtom_vx)[0] = .4;
    sim.run(frame, 0);
    EXPECT_EQ(frame.span(kAtom_fx)[0], -3);
    EXPECT_EQ(frame.span(kAtom_vx)[0], static_cast<StorageReal>(.4));
    EXPECT_EQ(force.builds, 1);
    EXPECT_EQ(force.initial_calls, 2);
    EXPECT_EQ(force.invalidations, 1);
    sim.run(frame, 0);
    EXPECT_EQ(force.initial_calls, 2);
}

TEST(Runtime, RefreshExternalInputsKeepsUserVelocityOnIdentityChange)
{
    auto frame = inputs();
    InputForce force;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{.01});
    sim.on(md::Phase::initial_integrate).add(cpu::md::InitVelocity{300, 17});
    sim.on(md::Phase::force).add_ref(force);
    sim.build();
    sim.run(frame, 0);
    frame.set_nlocal(2);
    frame.span(kAtom_type)[0] = 8;
    frame.span(kAtom_vx)[0] = .321;
    sim.run(frame, 0);
    EXPECT_EQ(force.builds, 1);
    EXPECT_EQ(force.invalidations, 1);
    EXPECT_EQ(frame.span(kAtom_vx)[0], static_cast<StorageReal>(.321));
    EXPECT_EQ(frame.nlocal(), 2);
}

TEST(Runtime, RefreshExternalInputsRejectsUnknownCacheBeforeInvalidating)
{
    auto frame = inputs();
    InputForce force;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{.01});
    sim.on(md::Phase::force).add_ref(force);
    sim.on(md::Phase::end_of_step).add(UnknownCache{});
    sim.build();
    sim.run(frame, 0);
    frame.span(kAtom_type)[0] = 8;
    EXPECT_THROW(sim.run(frame, 0), std::runtime_error);
    EXPECT_EQ(force.invalidations, 0);
    frame.span(kAtom_type)[0] = 1;
    EXPECT_NO_THROW(sim.run(frame, 0));
    EXPECT_EQ(force.builds, 1);
}

TEST(Runtime, RefreshExternalInputsInvalidatesAgainAfterFailedRefresh)
{
    auto frame = inputs();
    InputForce force;
    ThrowingInputCache cache;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{.01});
    sim.on(md::Phase::force).add_ref(force);
    sim.on(md::Phase::end_of_step).add_ref(cache);
    sim.build();
    sim.run(frame, 0);
    frame.span(kAtom_type)[0] = 8;
    cache.fail = true;
    EXPECT_THROW(sim.run(frame, 0), std::runtime_error);
    EXPECT_EQ(force.invalidations, 1);
    frame.span(kAtom_type)[0] = 1;
    cache.fail = false;
    EXPECT_NO_THROW(sim.run(frame, 0));
    EXPECT_EQ(force.invalidations, 2);
    EXPECT_EQ(force.builds, 1);
    EXPECT_EQ(force.initial_calls, 2);
}
#endif

// ════ Communication setup (LAMMPS Verlet::setup) ═══════════════════════════

TEST(Runtime, BuildComponentsWrapsThenExchangesAndBuildsNeighbors)
{
    // LAMMPS Verlet::setup runs domain->pbc() + exchange + borders +
    // neighbor->build on every rank count. An owned row just outside the box
    // is wrapped in before the neighbor list is rebuilt from it.
    auto frame = one_atom();
    frame.span(kAtom_x)[0] = -0.5;
    SpyComm comm;
    SpyNeighbor neigh;
    Hook hook;
    auto plan = md_plan(neigh, hook);

    cpu::Runtime rt;
    rt.init();
    rt.load(plan);
    rt.set_frame(frame);
    bind_spy(rt, comm);
    rt.build_components();

    EXPECT_EQ(rt.context().mpi_size, 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 9.5);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_y)[0], 1.0);
    EXPECT_EQ(comm.n_exchange, 1);
    EXPECT_EQ(comm.n_borders, 1);
    EXPECT_EQ(neigh.n_launch, 1);
    EXPECT_EQ(comm.n_forward, 0);
}

TEST(Runtime, BuildComponentsExchangesAndBuildsNeighborsUnderMpi)
{
    auto frame = one_atom();
    SpyComm comm;
    SpyNeighbor neigh;
    Hook hook;
    auto plan = md_plan(neigh, hook);

    cpu::Runtime rt;
    rt.init();
    rt.context().mpi_size = 2;
    rt.load(plan);
    rt.set_frame(frame);
    bind_spy(rt, comm);
    rt.build_components();

    EXPECT_EQ(comm.n_exchange, 1);
    EXPECT_EQ(comm.n_borders, 1);
    EXPECT_EQ(neigh.n_launch, 1);
    EXPECT_EQ(comm.n_forward, 0);
    EXPECT_EQ(comm.n_reverse, 0);
}

TEST(Runtime, BuildComponentsRejectsTwoNeighborProviders)
{
    auto frame = one_atom();
    SpyNeighbor first;
    SpyNeighbor second;
    Hook hook;
    auto plan = md_plan(first, hook);
    add_op(plan, md::Phase::neighbor, second);
    cpu::Runtime rt;
    rt.init();
    rt.load(plan);
    rt.set_frame(frame);
    EXPECT_THROW(rt.build_components(), std::runtime_error);
}

TEST(Runtime, BuildComponentsValidatesInteractionCutoffNotEnumerationReach)
{
    for (double cutoff : {2.5, 2.7})
    {
        SpyNeighbor neighbor;
        neighbor.reach = 2.8;
        CutoffConsumer consumer;
        consumer.cutoff = cutoff;
        Hook hook;
        SpyComm comm;
        auto plan = md_plan(neighbor, hook);
        add_op(plan, md::Phase::force, consumer);
        auto frame = one_atom();
        cpu::Runtime runtime;
        runtime.init();
        runtime.load(plan);
        runtime.set_frame(frame);
        bind_spy(runtime, comm);
        if (cutoff == 2.5)
        {
            EXPECT_NO_THROW(runtime.build_components());
            // halo dependency 5 plus the actual .3 skin, not ten percent.
            EXPECT_NEAR(comm.ghost_cutoff, 5.3, 1e-14);
        }
        else
        {
            EXPECT_THROW(runtime.build_components(), std::runtime_error);
        }
        runtime.destroy_components();
    }
}

TEST(Runtime, BuildComponentsValidatesNestedDescendantCutoff)
{
    class ContractChild : public cpu::Driver<scf::Phase>
    {
        void validate_components() const override {}
    } child;
    SpyNeighbor neighbor;
    neighbor.reach = 2.8;
    CutoffConsumer consumer;
    child.on(scf::Phase::check).add_ref(consumer);
    ReplayableLoop parent;
    parent.on(md::Phase::neighbor).add_ref(neighbor);
    parent.on(md::Phase::force).add_ref(child, 0, 1);
    parent.build();
    auto frame = one_atom();
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(parent.plan());
    runtime.set_frame(frame);
    EXPECT_THROW(runtime.build_components(), std::runtime_error);
}

TEST(Runtime, LoadClearsCommReachWhenNeighborRemoved)
{
    auto frame = one_atom();
    SpyComm comm;
    SpyNeighbor neighbor;
    neighbor.reach = 3.0;
    Hook hook;
    auto plan = md_plan(neighbor, hook);
    cpu::Runtime rt;
    rt.init();
    rt.load(plan);
    rt.set_frame(frame);
    bind_spy(rt, comm);
    rt.build_components();
    rt.prepare_run();
    EXPECT_DOUBLE_EQ(comm.ghost_cutoff, 3.0);

    Plan<cpu::Component> without_neighbor;
    without_neighbor.kind = PhaseKind::MD;
    fill_slots<md::Phase>(without_neighbor);
    add_op(without_neighbor, md::Phase::end_of_step, hook);
    rt.load(without_neighbor);
    rt.prepare_run();
    EXPECT_DOUBLE_EQ(comm.ghost_cutoff, 0.0);
}

#ifdef ATV_HAS_NEIGHBOR
/// `load` rescans the live consumers and reconfigures the provider's lists: a
/// Full consumer added by `build_plan` + `load` makes the list publish a full
/// view, and `destroy_plan` + `load` of the old plan drops it again.
TEST(Runtime, LoadReconfiguresNeighborListsFromLiveConsumers)
{
    class Consumer : public cpu::Component, public cpu::NeighborConsumer
    {
      public:
        explicit Consumer(cpu::NeighborListMode mode) : mode_(mode) {}
        [[nodiscard]] std::string name() const override { return "neighbor_consumer"; }
        void launch(const cpu::LaunchContext& /*ctx*/) override {}
        [[nodiscard]] AccReal neighbor_cutoff() const override { return 2.0; }
        [[nodiscard]] cpu::NeighborListMode neighbor_list_mode() const override { return mode_; }
        [[nodiscard]] const cpu::NeighborConsumer* as_neighbor_consumer() const override { return this; }

      private:
        cpu::NeighborListMode mode_;
    } half(cpu::NeighborListMode::Half), full(cpu::NeighborListMode::Full);
    auto frame = two_atoms();
    cpu::NeighborList<> nl(2.0, 0.4);
    PlanBuilder<cpu::Component> builder;
    builder.add({0, 0, &nl});
    builder.add({0, 1, &half});
    const auto initial = builder.build(1);
    builder.add({0, 2, &full});
    const auto combined = builder.build(1);
    Plan<cpu::Component> addition;
    addition.lifecycle_only = {&full};
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(initial);
    runtime.set_frame(frame);
    runtime.build_components();
    auto& ctx = runtime.context();
    nl.launch({ctx, frame, 0, 0});
    EXPECT_EQ(ctx.md.full_pair_list, nullptr);
    runtime.build_plan(addition);
    runtime.load(combined);
    nl.launch({ctx, frame, 0, 0});
    ASSERT_NE(ctx.md.full_pair_list, nullptr);
    ASSERT_NE(ctx.md.pair_list, nullptr);
    EXPECT_EQ(ctx.md.full_pair_list->total_pairs, 2);
    EXPECT_EQ(ctx.md.pair_list->total_pairs, 1);
    runtime.destroy_plan(addition);
    runtime.load(initial);
    EXPECT_EQ(ctx.md.full_pair_list, nullptr);
    EXPECT_EQ(ctx.md.pair_list->total_pairs, 1);
    runtime.destroy_components();
}
#endif

// ════ Initial forces (prepare_run) ═════════════════════════════════════════

TEST(Runtime, PrepareRunSeedsForcesOnceWithoutOtherPhases)
{
    {
        SCOPED_TRACE("MD plan: Verlet comm around the force pipeline");
        auto frame = one_atom();
        SpyComm comm;
        SpyNeighbor neigh;
        Hook observer;
        Hook integrate;
        Hook pre;
        Hook force;
        Hook post;
        std::vector<std::string> log;
        comm.log = &log;
        pre.label = "pre";
        pre.log = &log;
        pre.initialize = true;
        force.label = "force";
        force.log = &log;
        post.label = "post";
        post.log = &log;
        post.initialize = true;
        auto plan = md_plan(neigh, observer);
        add_op(plan, md::Phase::initial_integrate, integrate);
        add_op(plan, md::Phase::pre_force, pre);
        add_op(plan, md::Phase::force, force);
        add_op(plan, md::Phase::post_force, post);
        // An ordinary observer in post_force must not run during
        // initialization.
        add_op(plan, md::Phase::post_force, observer);
        cpu::Runtime rt;
        rt.init();
        rt.load(plan);
        rt.set_frame(frame);
        bind_spy(rt, comm);
        rt.build_components();
        comm.reset();
        log.clear();
        rt.prepare_run();
        const std::vector<std::string> expected{"pre", "force", "reverse", "post"};
        EXPECT_EQ(log, expected);
        EXPECT_TRUE(pre.saw_initializing);
        EXPECT_TRUE(force.saw_initializing);
        EXPECT_TRUE(post.saw_initializing);
        EXPECT_FALSE(rt.context().exec.initializing_forces);
        EXPECT_EQ(observer.n_launch, 0);
        EXPECT_EQ(integrate.n_launch, 0);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 1.0);
        rt.prepare_run();
        EXPECT_EQ(log, expected);
        EXPECT_EQ(comm.n_reverse, 1);
    }
    {
        SCOPED_TRACE("Minimizer plan: only the force slot");
        PreparationProbe force;
        PreparationProbe direction;
        PreparationProbe output;
        Plan<cpu::Component> plan;
        plan.kind = PhaseKind::Minimizer;
        for (int i = 0; i < slot_count<minimizer::Phase>(); ++i)
            plan.slots.push_back({i, {}});
        plan.slots[slot_of(minimizer::Phase::force)].ops.push_back({&force});
        plan.slots[slot_of(minimizer::Phase::search_direction)].ops.push_back({&direction});
        plan.slots[slot_of(minimizer::Phase::end_of_step)].ops.push_back({&output});
        cpu::Frame frame(1);
        frame.box = cpu::Box::cubic(10);
        cpu::Runtime runtime;
        runtime.init();
        runtime.load(plan);
        runtime.set_frame(frame);
        runtime.build_components();
        runtime.prepare_run();
        runtime.prepare_run();
        EXPECT_EQ(force.calls, 1);
        EXPECT_TRUE(force.initializing);
        EXPECT_EQ(direction.calls, 0);
        EXPECT_EQ(output.calls, 0);
        EXPECT_FALSE(runtime.context().exec.initializing_forces);
        runtime.destroy_components();
        runtime.shutdown();
    }
}

TEST(Runtime, PrepareRunKeepsForcesWhenOnlyAnObserverWasAdded)
{
    auto frame = one_atom();
    SpyComm comm;
    SpyNeighbor neighbor;
    Hook observer;
    Hook added_observer;
    Hook history;
    Hook force;
    Hook added_force;
    history.initialize = true;
    auto plan = md_plan(neighbor, observer);
    add_op(plan, md::Phase::pre_force, history);
    add_op(plan, md::Phase::force, force);
    cpu::Runtime rt;
    rt.init();
    rt.load(plan);
    rt.set_frame(frame);
    bind_spy(rt, comm);
    rt.build_components();
    rt.prepare_run();
    EXPECT_EQ(history.n_launch, 1);
    EXPECT_EQ(force.n_launch, 1);

    Plan<cpu::Component> additions;
    additions.lifecycle_only = {&added_observer};
    rt.build_plan(additions);
    add_op(plan, md::Phase::end_of_step, added_observer);
    rt.load(plan);
    rt.prepare_run();
    EXPECT_EQ(history.n_launch, 1);
    EXPECT_EQ(force.n_launch, 1);
    EXPECT_EQ(added_observer.n_launch, 0);

    additions.lifecycle_only = {&added_force};
    rt.build_plan(additions);
    add_op(plan, md::Phase::force, added_force);
    rt.load(plan);
    rt.prepare_run();
    EXPECT_EQ(history.n_launch, 2);
    EXPECT_EQ(force.n_launch, 2);
    EXPECT_EQ(added_force.n_launch, 1);
    EXPECT_EQ(added_observer.n_launch, 0);
    rt.prepare_run();
    EXPECT_EQ(history.n_launch, 2);
    EXPECT_EQ(force.n_launch, 2);
    EXPECT_EQ(added_force.n_launch, 1);
}

TEST(Runtime, PrepareRunRefreshesSlabsAfterExternalCellChange)
{
    auto frame = one_atom();
    SpyComm comm;
    SpyNeighbor neighbor;
    neighbor.delay = 1;
    Hook hook;
    Hook force;
    auto plan = md_plan(neighbor, hook);
    add_op(plan, md::Phase::force, force);
    cpu::Runtime rt;
    rt.init();
    rt.load(plan);
    rt.set_frame(frame);
    bind_spy(rt, comm);
    rt.build_components();
    rt.prepare_run();
    EXPECT_EQ(force.n_launch, 1);
    ASSERT_NE(rt.context().md.dd, nullptr);
    const auto* dd = rt.context().md.dd;
    auto cartesian_slab = [&] {
        return frame.box.cartesian_bounds(Vec3{dd->sublo[0], dd->sublo[1], dd->sublo[2]},
                                          Vec3{dd->subhi[0], dd->subhi[1], dd->subhi[2]});
    };
    EXPECT_DOUBLE_EQ(dd->subhi[0], 1.0);
    EXPECT_DOUBLE_EQ(cartesian_slab().second[0], 10.0);
    EXPECT_EQ(comm.n_borders, 1);

    auto cell = frame.box.cell();
    cell(0, 1) = 1.5;
    frame.box.set_cell(cell);
    rt.prepare_run();
    EXPECT_EQ(force.n_launch, 2);
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_DOUBLE_EQ(rt.context().md.dd->sublo[d], 0.0);
        EXPECT_DOUBLE_EQ(rt.context().md.dd->subhi[d], 1.0);
    }
    EXPECT_DOUBLE_EQ(cartesian_slab().second[0], 11.5);
    EXPECT_EQ(comm.n_borders, 2);
    frame.box = cpu::Box::cubic(12.0);
    rt.prepare_run();
    EXPECT_EQ(force.n_launch, 3);
    EXPECT_EQ(comm.n_borders, 3);
    const auto bounds = cartesian_slab();
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_DOUBLE_EQ(dd->sublo[d], 0.0);
        EXPECT_DOUBLE_EQ(dd->subhi[d], 1.0);
        EXPECT_DOUBLE_EQ(bounds.first[d], 0.0);
        EXPECT_DOUBLE_EQ(bounds.second[d], 12.0);
    }
}

TEST(Runtime, PrepareRunSortsAtomsBetweenExchangeAndBorders)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_x)[0] = 8;
    frame.span(kAtom_x)[1] = 1;
    frame.span(kAtom_tag)[0] = 80;
    frame.span(kAtom_tag)[1] = 10;
    class SortingNeighbor : public SpyNeighbor
    {
      public:
        cpu::md::AtomSortState sorting;
        void activate(cpu::Context& context) override { context.md.atom_sort = &sorting; }
        void launch(const cpu::LaunchContext& ctx) override
        {
            EXPECT_EQ(ctx.frame.span(kAtom_tag)[0], 10);
            SpyNeighbor::launch(ctx);
        }
    } neighbor;
    neighbor.reach = 2;
    neighbor.sorting.configure(1, 1);
    class OrderingComm : public SpyComm
    {
      public:
        void exchange(const cpu::LaunchContext& ctx) override
        {
            EXPECT_EQ(ctx.frame.span(kAtom_tag)[0], 80);
            SpyComm::exchange(ctx);
        }
        void borders(const cpu::LaunchContext& ctx) override
        {
            EXPECT_EQ(ctx.frame.span(kAtom_tag)[0], 10);
            SpyComm::borders(ctx);
        }
    } comm;
    Hook hook;
    auto plan = md_plan(neighbor, hook);
    cpu::Runtime rt;
    rt.init();
    rt.load(plan);
    rt.set_frame(frame);
    bind_spy(rt, comm);
    rt.build_components();
    rt.prepare_run();
    EXPECT_EQ(comm.n_exchange, 1);
    EXPECT_EQ(comm.n_borders, 1);
    EXPECT_EQ(neighbor.n_launch, 1);
    EXPECT_FALSE(neighbor.sorting.due()); // sorted at this step, due again at the next
    neighbor.sorting.advance_to(1);
    EXPECT_TRUE(neighbor.sorting.due());
}

TEST(Runtime, PrepareRunLeavesInitialForcesOutOfProfile)
{
    auto frame = one_atom();
    SpyComm comm;
    SpyNeighbor neighbor;
    Hook observer;
    Hook force;
    auto plan = md_plan(neighbor, observer);
    add_op(plan, md::Phase::force, force);
    cpu::Runtime runtime;
    runtime.init();
    runtime.enable_profiling(ProfileLevel::components);
    runtime.load(plan);
    runtime.set_frame(frame);
    bind_spy(runtime, comm);
    runtime.build_components();
    force.fail = true;
    EXPECT_THROW(runtime.prepare_run(), std::runtime_error);
    const Profile& profile = runtime.profile();
    EXPECT_EQ(profile.level(), ProfileLevel::components);
    force.fail = false;
    runtime.prepare_run();
    for (std::size_t i = 0; i < profile.size(); ++i)
        EXPECT_EQ(profile.stat(static_cast<SiteId>(i)).calls, 0u);
    EXPECT_EQ(profile.steps(), 0);
    runtime.step(0);
    EXPECT_EQ(profile.steps(), 1);
    std::uint64_t forwards = 0;
    std::uint64_t reverses = 0;
    for (std::size_t i = 0; i < profile.size(); ++i)
    {
        const ProfileKey key = profile.key(static_cast<SiteId>(i));
        if (key.component == "comm_forward")
        {
            forwards += profile.stat(static_cast<SiteId>(i)).calls;
            EXPECT_EQ(key.category, ProfileCategory::comm);
            EXPECT_EQ(key.phase, "runtime");
        }
        if (key.component == "comm_reverse")
            reverses += profile.stat(static_cast<SiteId>(i)).calls;
    }
    EXPECT_EQ(forwards, 1u);
    EXPECT_EQ(reverses, 1u);
}

// ════ MD step: Verlet::run comm ════════════════════════════════════════════

/// nflag == 0: forward comm only, no neighbor build, reverse every step.
TEST(Runtime, StepForwardsGhostsWithoutReneighbor)
{
    auto frame = one_atom();
    SpyComm comm;
    SpyNeighbor neigh;
    EngineStub engine;
    Hook hook;
    auto plan = md_plan(neigh, hook, &engine);

    cpu::Runtime rt;
    rt.init();
    rt.load(plan);
    rt.set_frame(frame);
    bind_spy(rt, comm);
    rt.build_components();
    rt.prepare_run();
    // Count the steps only; the setup's pbc + exchange + borders + build
    // is BuildComponentsWrapsThenExchangesAndBuildsNeighbors's.
    comm.reset();
    neigh.n_launch = 0;

    for (int s = 0; s < 9; ++s)
        rt.step(s);

    EXPECT_EQ(neigh.n_decide, 9);
    EXPECT_EQ(neigh.n_launch, 0);
    EXPECT_EQ(comm.n_forward, 9);
    EXPECT_EQ(comm.n_borders, 0);
    EXPECT_EQ(comm.n_exchange, 0);
    EXPECT_EQ(comm.n_reverse, 9);
    EXPECT_EQ(comm.n_forward + comm.n_borders, 9);
    EXPECT_EQ(engine.n_launch, 0);
    EXPECT_EQ(hook.n_launch, 9);
}

/// nflag == 1: exchange + borders + neighbor build; reverse comm still runs
/// every step, not gated on nflag.
TEST(Runtime, StepExchangesBordersAndBuildsOnReneighbor)
{
    auto frame = one_atom();
    SpyComm comm;
    SpyNeighbor neigh;
    EngineStub engine;
    Hook hook;
    auto plan = md_plan(neigh, hook, &engine);

    cpu::Runtime rt;
    rt.init();
    rt.load(plan);
    rt.set_frame(frame);
    bind_spy(rt, comm);
    rt.build_components();
    rt.prepare_run();
    // Count the steps only; the setup's pbc + exchange + borders + build
    // is BuildComponentsWrapsThenExchangesAndBuildsNeighbors's.
    comm.reset();
    neigh.n_launch = 0;

    for (int s = 0; s < 10; ++s)
        rt.step(s);

    EXPECT_EQ(neigh.n_decide, 10);
    EXPECT_EQ(neigh.n_launch, 1);
    EXPECT_EQ(comm.n_forward, 9);
    EXPECT_EQ(comm.n_borders, 1);
    EXPECT_EQ(comm.n_exchange, 1);
    EXPECT_EQ(comm.n_reverse, 10);
    EXPECT_EQ(comm.n_forward + comm.n_borders, 10);
    EXPECT_EQ(engine.n_launch, 0);
    EXPECT_EQ(hook.n_launch, 10);
}

TEST(Runtime, StepOrdersForwardBeforeReverse)
{
    auto frame = one_atom();
    SpyComm comm;
    SpyNeighbor neigh;
    Hook hook;
    std::vector<std::string> log;
    comm.log = &log;
    auto plan = md_plan(neigh, hook);

    cpu::Runtime rt;
    rt.init();
    rt.load(plan);
    rt.set_frame(frame);
    bind_spy(rt, comm);
    rt.build_components();
    rt.prepare_run();
    log.clear(); // the setup's exchange + borders are not this step's
    rt.step(0);

    ASSERT_EQ(log.size(), 2u);
    EXPECT_EQ(log[0], "forward");
    EXPECT_EQ(log[1], "reverse");
}

TEST(Runtime, StepOrdersExchangeBordersBeforeReverseOnReneighbor)
{
    auto frame = one_atom();
    SpyComm comm;
    SpyNeighbor neigh;
    Hook hook;
    std::vector<std::string> log;
    comm.log = &log;
    auto plan = md_plan(neigh, hook);

    cpu::Runtime rt;
    rt.init();
    rt.load(plan);
    rt.set_frame(frame);
    bind_spy(rt, comm);
    rt.build_components();
    rt.prepare_run();
    log.clear(); // the setup's exchange + borders are not this step's
    for (int s = 0; s < 10; ++s)
        rt.step(s);

    std::vector<std::string> rebuild;
    for (std::size_t i = 0; i + 2 < log.size(); ++i)
    {
        if (log[i] == "exchange" && log[i + 1] == "borders")
        {
            rebuild.assign(log.begin() + static_cast<std::ptrdiff_t>(i),
                           log.begin() + static_cast<std::ptrdiff_t>(i) + 3);
            break;
        }
    }
    ASSERT_EQ(rebuild.size(), 3u);
    EXPECT_EQ(rebuild[0], "exchange");
    EXPECT_EQ(rebuild[1], "borders");
    EXPECT_EQ(rebuild[2], "reverse");
}

// ════ Linear (Evaluate / Minimize) force slot comm ═════════════════════════

TEST(Runtime, StepWrapsCommAroundLinearForceSlot)
{
    for (const PhaseKind kind : {PhaseKind::Evaluate, PhaseKind::Minimizer})
    {
        SCOPED_TRACE(phase_kind_name(kind));
        auto frame = one_atom();
        SpyComm comm;
        EngineStub engine;
        Hook hook;
        std::vector<std::string> log;
        comm.log = &log;
        hook.log = &log;

        Plan<cpu::Component> plan;
        plan.kind = kind;
        if (kind == PhaseKind::Evaluate)
        {
            fill_slots<evaluate::Phase>(plan);
            add_op(plan, evaluate::Phase::evaluate, engine);
            add_op(plan, evaluate::Phase::evaluate, hook);
        }
        else
        {
            fill_slots<minimizer::Phase>(plan);
            add_op(plan, minimizer::Phase::force, engine);
            add_op(plan, minimizer::Phase::force, hook);
        }

        cpu::Runtime rt;
        rt.init();
        rt.load(plan);
        rt.set_frame(frame);
        bind_spy(rt, comm);
        rt.build_components();
        if (kind == PhaseKind::Minimizer)
        {
            rt.prepare_run();
            hook.n_launch = 0;
        }
        // The force slot's comm only; the setup's is not part of it.
        comm.reset();
        log.clear();
        rt.step(0);

        EXPECT_EQ(engine.n_launch, 0);
        EXPECT_EQ(hook.n_launch, 1);
        EXPECT_EQ(comm.n_reverse, 1);
        EXPECT_TRUE((comm.n_forward == 1 && comm.n_exchange == 0 && comm.n_borders == 0) ||
                    (comm.n_forward == 0 && comm.n_exchange == 1 && comm.n_borders == 1));
        ASSERT_GE(log.size(), 2u);
        EXPECT_EQ(log.back(), "reverse");
        bool hook_before_reverse = false;
        for (std::size_t i = 0; i + 1 < log.size(); ++i)
        {
            if (log[i] == "hook" && log[i + 1] == "reverse")
                hook_before_reverse = true;
        }
        EXPECT_TRUE(hook_before_reverse);
        if (kind == PhaseKind::Evaluate)
        {
            EXPECT_TRUE(log.front() == "forward" || log.front() == "exchange");
        }
    }
}

TEST(Runtime, RunStageWrapsCommAroundForceSlot)
{
    auto frame = one_atom();
    SpyComm comm;
    EngineStub engine;
    Hook hook;
    std::vector<std::string> log;
    comm.log = &log;
    hook.log = &log;

    Plan<cpu::Component> plan;
    plan.kind = PhaseKind::Minimizer;
    fill_slots<minimizer::Phase>(plan);
    add_op(plan, minimizer::Phase::force, engine);
    add_op(plan, minimizer::Phase::force, hook);

    cpu::Runtime rt;
    rt.init();
    rt.load(plan);
    rt.set_frame(frame);
    bind_spy(rt, comm);
    rt.build_components();
    // The force slot's comm only; the setup's is not part of it.
    comm.reset();
    log.clear();
    rt.run_stage(minimizer::Phase::force, 0);

    EXPECT_EQ(engine.n_launch, 0);
    EXPECT_EQ(hook.n_launch, 1);
    EXPECT_EQ(comm.n_reverse, 1);
    EXPECT_TRUE((comm.n_forward == 1 && comm.n_exchange == 0 && comm.n_borders == 0) ||
                (comm.n_forward == 0 && comm.n_exchange == 1 && comm.n_borders == 1));
    ASSERT_GE(log.size(), 2u);
    EXPECT_EQ(log.back(), "reverse");
}

/// The reneighbor decision of a linear plan sees the line search's move,
/// whichever entry point dispatches it (0: step, 1: step_stage per slot,
/// 2: run_stage per phase).
TEST(Runtime, StepDecidesReneighborAfterLineSearchMovement)
{
    for (const int mode : {0, 1, 2})
    {
        SCOPED_TRACE(mode);
        auto frame = one_atom();
        class PositionNeighbor : public SpyNeighbor
        {
          public:
            double seen = 0;
            bool decide_reneighbor(cpu::Context& /*unused*/, cpu::Frame& frame, bool /*unused*/) override
            {
                ++n_decide;
                seen = frame.span(kAtom_x)[0];
                return seen > 2.0;
            }
        } neighbor;
        Hook move;
        Hook force;
        move.action = [](const cpu::LaunchContext& ctx) { ctx.frame.span(kAtom_x)[0] = 3.0; };
        SpyComm comm;
        Plan<cpu::Component> plan;
        plan.kind = PhaseKind::Minimizer;
        fill_slots<minimizer::Phase>(plan);
        add_op(plan, minimizer::Phase::line_search, move);
        add_op(plan, minimizer::Phase::force, neighbor);
        add_op(plan, minimizer::Phase::force, force);
        cpu::Runtime runtime;
        runtime.init();
        runtime.load(plan);
        runtime.set_frame(frame);
        bind_spy(runtime, comm);
        runtime.build_components();
        runtime.prepare_run();
        comm.reset();
        neighbor.n_decide = 0;
        if (mode == 2)
        {
            runtime.run_stage(minimizer::Phase::line_search, 0);
            runtime.run_stage(minimizer::Phase::force, 0);
        }
        else if (mode == 1)
        {
            for (int slot = 0; slot < slot_count<minimizer::Phase>(); ++slot)
                runtime.step_stage(slot, 0);
        }
        else
        {
            runtime.step(0);
        }
        EXPECT_EQ(neighbor.n_decide, 1);
        EXPECT_DOUBLE_EQ(neighbor.seen, 3.0);
        EXPECT_EQ(comm.n_exchange, 1);
        EXPECT_EQ(comm.n_forward, 0);
        runtime.destroy_components();
    }
}

#ifdef ATV_HAS_MINIMIZER
/// Trial-force reuse is gated on EVERY op of the force slot: a component
/// that does not declare itself trial-invariant shares the slot with an
/// invariant well, so no committed evaluation is skipped.
TEST(Runtime, StepReplaysForceSlotWhenAnOpIsNotTrialInvariant)
{
    const auto run =
        atv_test::minimize::run_on_counting_well(cpu::minimizer::LBFGS{}, /*invariant=*/true, /*with_hook=*/true);
    EXPECT_EQ(run.committed, atv_test::minimize::kReuseIterations);
}
#endif

// ════ Staged dispatch (step_stage) ═════════════════════════════════════════

/// Every component launch runs inside a resolution window: a component that
/// resolves column keys inside its per-atom loop exceeds the budget and the
/// step throws. Evaluate is the vehicle; the window bookkeeping itself
/// (`Frame::begin/end_resolution_window`) is tested in cpu/frame.
TEST(Runtime, StepRejectsComponentOverResolutionBudget)
{
    cpu::Frame frame(4);
    cpu::Evaluate eval;
    eval.on(evaluate::Phase::evaluate).add(KeyLookupInALoop{});
    eval.build();
    EXPECT_THROW(eval.run(frame), std::logic_error);
}

TEST(Runtime, StepStageHonoursFrequencyAndCountsCompletedSteps)
{
    using P = sampling::Phase;
    cpu::Frame frame(1);
    LifecycleProbe probe("cadence");
    probe.cadence = 2;
    LiveLoop loop;
    loop.on(P::end_of_step).add_ref(probe);
    loop.build();
    loop.enable_profiling(ProfileLevel::components);
    loop.begin_run_(frame);
    auto& runtime = loop.runtime();
    runtime.step_stage(slot_of(P::energy), 1);
    EXPECT_EQ(runtime.profile().steps(), 0);
    runtime.step_stage(slot_of(P::end_of_step), 1);
    EXPECT_EQ(probe.launches, 0);
    runtime.step_stage(slot_of(P::end_of_step), 2);
    EXPECT_EQ(probe.launches, 1);
    EXPECT_EQ(runtime.profile().steps(), 2);
    loop.flush_live_();
}

TEST(Runtime, StepStageRebuildsNeighborsForEverySamplingScore)
{
    auto frame = one_atom();
    SpyNeighbor neighbor;
    SpyComm comm;
    Hook score;
    score.action = [&](const cpu::LaunchContext&) {
        EXPECT_EQ(neighbor.n_launch, comm.n_borders);
        EXPECT_EQ(comm.n_borders, score.n_launch);
    };
    Plan<cpu::Component> plan;
    plan.kind = PhaseKind::Sampling;
    fill_slots<sampling::Phase>(plan);
    add_op(plan, sampling::Phase::energy, neighbor);
    add_op(plan, sampling::Phase::energy, score);
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(plan);
    runtime.set_frame(frame);
    bind_spy(runtime, comm);
    runtime.build_components();
    EXPECT_EQ(neighbor.n_launch, 0);
    frame.span(kAtom_x)[0] = 3; // proposal
    runtime.step_stage(slot_of(sampling::Phase::energy), 0);
    frame.span(kAtom_x)[0] = 1; // rollback
    runtime.step_stage(slot_of(sampling::Phase::energy), 0);
    EXPECT_EQ(neighbor.n_launch, 2);
    EXPECT_EQ(comm.n_exchange, 2);
    EXPECT_EQ(comm.n_borders, 2);
    EXPECT_EQ(comm.n_reverse, 2);
    EXPECT_EQ(score.n_launch, 2);
}

// ════ Replay (run_stage) ═══════════════════════════════════════════════════

/// `Runtime::run_slot_` — the replay behind `run_stage` — once skipped driver
/// ops, so every Minimize line-search trial and every PathDriver per-replica
/// pass evaluated a zeroed frame. The counter is bound INSIDE the nested
/// loop's own plan, so it can only be reached by re-entering the node.
TEST(Runtime, RunStageReentersNestedDriverNode)
{
    cpu::Frame frame = two_atoms();

    MethodLoop method;
    Hook counter; // counts one launch per nested re-entry
    method.on(scf::Phase::fock).add_ref(counter);

    ReplayableLoop outer;
    outer.on(md::Phase::force).add_ref(method, /*order=*/0, /*budget=*/1);
    outer.build();

    outer.begin(frame);
    outer.one_step(0);
    const int after_step = counter.n_launch;

    outer.replay(md::Phase::force, /*s=*/0);
    const int after_replay = counter.n_launch;
    outer.finish();

    EXPECT_EQ(after_step, 2) << "initial force setup and the production step each dispatch the node";
    EXPECT_EQ(after_replay, 3) << "run_stage(force) did not re-enter the nested driver node "
                                  "(calls stayed at the step value) — Runtime::run_slot_ skips "
                                  "driver ops, so every line-search trial and every per-replica "
                                  "force pass evaluates a zeroed frame";
}

/// A nested electronic plan records its own sites, inside the parent op that
/// dispatched it, as the CUDA backend does.
TEST(Runtime, StepPlanRecordsNestedElectronicSites)
{
    cpu::Frame frame = two_atoms();
    MethodLoop method;
    Hook fock;
    fock.label = "fock_probe";
    method.on(scf::Phase::fock).add_ref(fock);
    ReplayableLoop outer;
    outer.on(md::Phase::force).add_ref(method, /*order=*/0, /*budget=*/3);
    outer.build();
    outer.enable_profiling(ProfileLevel::components);
    outer.begin(frame);
    outer.one_step(0);
    outer.one_step(1);
    outer.finish();
    const Profile& profile = outer.profile();
    std::uint64_t nested = 0;
    std::uint64_t inner = 0;
    double nested_s = 0;
    double inner_s = 0;
    for (std::size_t i = 0; i < profile.size(); ++i)
    {
        const auto id = static_cast<SiteId>(i);
        const ProfileKey key = profile.key(id);
        if (key.component == "nested_driver")
        {
            nested += profile.stat(id).calls;
            nested_s += profile.stat(id).total_s;
        }
        if (key.path() == "scf/fock/fock_probe")
        {
            inner += profile.stat(id).calls;
            inner_s += profile.stat(id).total_s;
        }
    }
    // Two production steps (the initial force setup is outside the profile),
    // three nested iterations each.
    EXPECT_EQ(nested, 2u);
    EXPECT_EQ(inner, 6u);
    EXPECT_LE(inner_s, nested_s); // the parent op is inclusive
    EXPECT_EQ(fock.n_launch, 9);  // and the setup pass ran its 3 untimed
}

/// An electronic method rebuilds its stages for every solve inside the plan of
/// its host. A long run must not add profile sites for them.
TEST(Runtime, DestroyPlanFreesTheProfileSitesOfItsComponents)
{
    LifecycleProbe host("host");
    PlanBuilder<cpu::Component> outer;
    outer.add({0, 0, &host});
    const auto outer_plan = outer.build(1);
    cpu::Frame frame(1);
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(outer_plan);
    runtime.set_frame(frame);
    runtime.build_components();
    // All alive until the end: no address is used twice.
    std::vector<std::unique_ptr<LifecycleProbe>> stages;
    std::vector<std::unique_ptr<const Plan<cpu::Component>>> plans;
    std::vector<std::size_t> sites;
    for (int solve = 0; solve < 3; ++solve)
    {
        stages.push_back(std::make_unique<LifecycleProbe>("stage"));
        PlanBuilder<cpu::Component> inner;
        inner.add({0, 0, stages.back().get()});
        const auto& plan = *plans.emplace_back(std::make_unique<const Plan<cpu::Component>>(inner.build(1)));
        runtime.build_plan(plan);
        runtime.step_plan(plan, 0);
        runtime.destroy_plan(plan);
        EXPECT_EQ(stages.back()->launches, 1);
        sites.push_back(runtime.profile().size());
    }
    EXPECT_EQ(sites, std::vector<std::size_t>(3, sites.front()));
    runtime.destroy_components();
}

TEST(Runtime, RunStageRestoresResolutionWindowOnException)
{
    class Throwing : public cpu::Component
    {
      public:
        [[nodiscard]] std::string name() const override { return "throwing_replay"; }
        void launch(const cpu::LaunchContext& /*ctx*/) override { throw std::runtime_error("replay failure"); }
    } throwing;
    auto frame = two_atoms();
    ReplayableLoop outer;
    outer.on(md::Phase::force).add_ref(throwing);
    outer.build();
    outer.begin(frame);
    frame.begin_resolution_window(123);
    const auto before = frame.resolution_window();
    EXPECT_THROW(outer.replay(md::Phase::force, 0), std::runtime_error);
    const auto after = frame.resolution_window();
    EXPECT_EQ(after.active, before.active);
    EXPECT_EQ(after.budget, before.budget);
    EXPECT_EQ(after.count, before.count);
    frame.restore_resolution_window({});
    outer.finish();
}

// ════ Nested plans (step_plan) ═════════════════════════════════════════════

TEST(Runtime, StepPlanRunsNestedMdWithVerletCommAndRestoresParent)
{
    auto frame = one_atom();
    SpyComm comm;
    SpyNeighbor parent_neighbor;
    SpyNeighbor child_neighbor;
    cpu::PairList parent_pairs;
    cpu::PairList child_pairs;
    parent_neighbor.published = &parent_pairs;
    child_neighbor.published = &child_pairs;
    Hook parent_observer;
    Hook child_observer;
    Hook parent_force;
    Hook child_force;
    std::vector<std::string> log;
    comm.log = &log;
    parent_force.label = "parent_force";
    parent_force.log = &log;
    child_force.label = "child_force";
    child_force.log = &log;
    child_observer.label = "child_end";
    child_observer.log = &log;
    auto parent = md_plan(parent_neighbor, parent_observer);
    auto child = md_plan(child_neighbor, child_observer);
    add_op(parent, md::Phase::force, parent_force);
    add_op(child, md::Phase::force, child_force);
    cpu::Runtime rt;
    rt.init();
    rt.load(parent);
    rt.set_frame(frame);
    bind_spy(rt, comm);
    rt.build_components();
    rt.prepare_run();
    rt.build_plan(child);
    const auto* parent_ghost = rt.context().md.ghost;
    log.clear();
    comm.reset();
    rt.step_plan(child, 0);
    const std::vector<std::string> expected{"exchange", "borders",     "child_force", "reverse",
                                            "forward",  "child_force", "reverse",     "child_end"};
    EXPECT_EQ(log, expected);
    EXPECT_EQ(child_neighbor.n_decide, 1);
    EXPECT_EQ(parent_neighbor.n_decide, 0);
    EXPECT_EQ(rt.context().md.comm, &comm);
    EXPECT_EQ(rt.context().md.pair_list, &parent_pairs);
    EXPECT_EQ(rt.context().md.ghost, parent_ghost);
    EXPECT_FALSE(rt.context().exec.initializing_forces);
    // Restoring a physical parent also invalidates its halo and forces:
    // they must be rebuilt before a subsequent integration can use them.
    log.clear();
    rt.prepare_run();
    const std::vector<std::string> restored{"exchange", "borders", "parent_force", "reverse"};
    EXPECT_EQ(log, restored);
    EXPECT_EQ(parent_observer.n_launch, 0);
    rt.destroy_plan(child);
}

TEST(Runtime, StepPlanRestoresParentAfterNestedForceFailure)
{
    auto frame = one_atom();
    SpyComm comm;
    SpyNeighbor parent_neighbor;
    SpyNeighbor child_neighbor;
    cpu::PairList parent_pairs;
    cpu::PairList child_pairs;
    parent_neighbor.published = &parent_pairs;
    child_neighbor.published = &child_pairs;
    Hook parent_observer;
    Hook child_observer;
    Hook parent_force;
    Hook child_force;
    child_force.fail = true;
    auto parent = md_plan(parent_neighbor, parent_observer);
    auto child = md_plan(child_neighbor, child_observer);
    add_op(parent, md::Phase::force, parent_force);
    add_op(child, md::Phase::force, child_force);
    cpu::Runtime rt;
    rt.init();
    rt.load(parent);
    rt.set_frame(frame);
    bind_spy(rt, comm);
    rt.build_components();
    rt.prepare_run();
    rt.build_plan(child);
    const auto* parent_ghost = rt.context().md.ghost;
    EXPECT_THROW(rt.step_plan(child, 0), std::runtime_error);
    EXPECT_EQ(rt.context().md.comm, &comm);
    EXPECT_EQ(rt.context().md.pair_list, &parent_pairs);
    EXPECT_EQ(rt.context().md.ghost, parent_ghost);
    EXPECT_FALSE(rt.context().exec.initializing_forces);
    EXPECT_EQ(child_observer.n_launch, 0);
    const int before = parent_force.n_launch;
    rt.prepare_run();
    EXPECT_EQ(parent_force.n_launch, before + 1);
    rt.prepare_run();
    EXPECT_EQ(parent_force.n_launch, before + 1);
    child_force.fail = false;
    EXPECT_NO_THROW(rt.step_plan(child, 0));
    EXPECT_EQ(child_observer.n_launch, 1);
    EXPECT_EQ(rt.context().md.pair_list, &parent_pairs);
    rt.destroy_plan(child);
}

TEST(Runtime, StepPlanRejectsPhysicalChildInsideActiveForcePipeline)
{
    for (bool child_is_md : {false, true})
    {
        for (bool through_scf : {false, true})
        {
            SCOPED_TRACE(child_is_md ? "MD child" : "Minimizer child");
            SCOPED_TRACE(through_scf ? "through SCF" : "direct");
            auto frame = one_atom();
            SpyComm comm;
            SpyNeighbor parent_neighbor;
            SpyNeighbor child_neighbor;
            Hook parent_observer;
            Hook child_observer;
            Hook parent_force;
            Hook child_force;
            Hook bridge;
            auto parent = md_plan(parent_neighbor, parent_observer);
            add_op(parent, md::Phase::force, parent_force);
            Plan<cpu::Component> child;
            if (child_is_md)
            {
                child = md_plan(child_neighbor, child_observer);
                add_op(child, md::Phase::force, child_force);
            }
            else
            {
                child.kind = PhaseKind::Minimizer;
                fill_slots<minimizer::Phase>(child);
                add_op(child, minimizer::Phase::force, child_force);
            }
            Plan<cpu::Component> scf_plan;
            scf_plan.kind = PhaseKind::SCF;
            fill_slots<scf::Phase>(scf_plan);
            add_op(scf_plan, scf::Phase::fock, bridge);
            cpu::Runtime rt;
            rt.init();
            rt.load(parent);
            rt.set_frame(frame);
            bind_spy(rt, comm);
            rt.build_components();
            rt.build_plan(child);
            rt.build_plan(scf_plan);
            child_force.action = [](const cpu::LaunchContext& ctx) { ctx.frame.span(kAtom_x)[0] = 5.0; };
            bridge.action = [&](const cpu::LaunchContext&) { rt.step_plan(child, 0); };
            parent_force.action = [&](const cpu::LaunchContext&) { rt.step_plan(through_scf ? scf_plan : child, 0); };
            comm.reset();
            EXPECT_THROW(rt.prepare_run(), std::runtime_error);
            EXPECT_EQ(comm.n_setup, 0);
            EXPECT_EQ(comm.n_exchange, 0);
            EXPECT_EQ(comm.n_borders, 0);
            EXPECT_EQ(comm.n_forward, 0);
            EXPECT_EQ(comm.n_reverse, 0);
            EXPECT_EQ(child_force.n_launch, 0);
            EXPECT_EQ(child_observer.n_launch, 0);
            EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 1.0);
            EXPECT_FALSE(rt.context().exec.initializing_forces);
            // The rejected child must leave the parent initialization
            // retryable.
            parent_force.action = {};
            EXPECT_NO_THROW(rt.prepare_run());
            EXPECT_EQ(comm.n_reverse, 1);
            rt.destroy_plan(scf_plan);
            rt.destroy_plan(child);
        }
    }
}
