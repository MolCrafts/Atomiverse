/// @file tests/cuda/driver/test_driver.cu
/// @brief Unit tests of `cuda::Driver<PhaseEnum>` (cuda/driver/driver.cuh),
///        driven through the CUDA presets `cuda::Evaluate`, `cuda::md::MD`
///        and `cuda::minimizer::Minimize`:
///        - `require_*` role gates run by `build()` / `validate_components()`;
///        - the PhaseKind gate of the categorical setters (`set_evaluator`,
///          `set_observer`);
///        - the live mount table and Plan recompilation of `build()`;
///        - the long-range real / reciprocal pairing checked by `build()`;
///        - criteria: `add_criterion_ref` lifecycle and the composition of
///          verdicts in `poll_criteria_`;
///        - `unfix`;
///        - borrowed execution of a nested CUDA driver
///          (`build_borrowed_` / `step_borrowed_` / `destroy_borrowed_`);
///        - device-decided loops (`run_device_loop_`): the device verdict
///          ends the loop, the graph is re-keyed by graph epochs, host-only
///          criteria and uncapturable stages are refused.
///
/// Apart from the borrowed-execution tests (which need a `cuda::Backend`),
/// these tests stop at `build()` / `unfix` and perform no device work.

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/driver_template.h"
#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/hf.cuh"
#include "atomiverse/cuda/component/integrator.cuh"
#include "atomiverse/cuda/component/optimizer.cuh"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/backend_traits.cuh"
#include "atomiverse/cuda/driver/criterion.cuh"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/driver/driver_node.h"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/scf/scf_evaluator.cuh"
#if defined(ATV_HAS_EVALUATE) && defined(ATV_HAS_NEIGHBOR)                     \
    && defined(ATV_HAS_POTENTIALS)
#include "atomiverse/cuda/longrange/ewald.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/coul_long.cuh"
#endif

using namespace ATV;

namespace {

bool message_mentions(const std::runtime_error& e, const std::string& needle) {
    return std::string(e.what()).find(needle) != std::string::npos;
}

// ── Role stubs ──────────────────────────────────────────────────────────────

class StubIntegrator : public ATV::cuda::Integrator {
  public:
    std::string name() const override { return "stub_integrator"; }
    void launch(const ATV::cuda::LaunchContext&) override {}
};

/// @brief The real `cuda::md::VelocityVerlet`, the integrator
///        `cuda::md::MD::validate_components()` accepts.
class VelocityVerletIntegrator : public ATV::cuda::md::VelocityVerlet {
  public:
    VelocityVerletIntegrator()
        : ATV::cuda::md::VelocityVerlet(/*dt [fs]=*/1.0) {}
};

class StubOptimizer : public ATV::cuda::Optimizer {
  public:
    std::string name() const override { return "stub_optimizer"; }
    void launch(const ATV::cuda::LaunchContext&) override {}
};

/// @brief A generic component with no energy / force capability.
class StubBareInfra : public ATV::cuda::Component {
  public:
    std::string name() const override { return "stub_bare_infra"; }
    void launch(const ATV::cuda::LaunchContext&) override {}
};

/// @brief Structural-only stub — `RoleFlag::FrameImmutable | Deferred`, so it
///        is never counted as a hot-path energy/force source.
class StubImmutableInfra : public ATV::cuda::Component {
  public:
    std::string name() const override { return "stub_immutable_infra"; }
    ATV::Role role() const override {
        return ATV::RoleFlag::FrameImmutable | ATV::RoleFlag::Deferred;
    }
    void launch(const ATV::cuda::LaunchContext&) override {}
};

class StubProbeEnergy : public ATV::cuda::Component {
  public:
    std::string name() const override { return "stub_probe_energy"; }
    bool provides_energy() const override { return true; }
    void launch(const ATV::cuda::LaunchContext&) override {}
};

class StubProbeForce : public ATV::cuda::Component {
  public:
    std::string name() const override { return "stub_probe_force"; }
    bool provides_force() const override { return true; }
    void launch(const ATV::cuda::LaunchContext&) override {}
};

/// @brief Hot-path force source (a `cuda::Potential`).
class StubForceEvaluator : public ATV::cuda::Potential {
  public:
    std::string name() const override { return "stub_force"; }
    void launch(const ATV::cuda::LaunchContext&) override {}
};

/// @brief Hot-path energy source (a `cuda::Potential`, structurally identical
///        to StubForceEvaluator).
class StubEnergyEvaluator : public ATV::cuda::Potential {
  public:
    std::string name() const override { return "stub_energy"; }
    void launch(const ATV::cuda::LaunchContext&) override {}
};

// An HF method is a nestable loop node carrying the HF tag (the shape of
// cuda::scf::RHF); registration copies the tag's provides_* onto its slot.
class StubHFMethod : public ATV::cuda::DriverNode, public ATV::cuda::HF {
  public:
    void build_on(ATV::cuda::Context&, ATV::cuda::Frame&) override {}
    int run_nested_erased(ATV::cuda::Context&, ATV::cuda::Frame&,
                          int) override {
        return 0;
    }
    void destroy_on(ATV::cuda::Context&, ATV::cuda::Frame&) override {}
};

class EvaluateKindProbe : public ATV::cuda::Component {
  public:
    std::string name() const override { return "evaluate_kind_probe"; }
    std::vector<ATV::DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::evaluate::Phase::evaluate, 0)};
    }
    void launch(const ATV::cuda::LaunchContext&) override {}
};

class LiveProbe : public ATV::cuda::Potential {
  public:
    std::string name() const override { return "live_probe"; }
    void launch(const ATV::cuda::LaunchContext&) override {}
};

class CountedObs : public ATV::cuda::Component {
  public:
    std::string name() const override { return "counted_obs"; }
    void launch(const ATV::cuda::LaunchContext&) override { ++launches; }
    int launches = 0;
};

// ── Criterion probes ────────────────────────────────────────────────────────

/// @brief A bare `cuda::Driver` whose criteria the test polls directly.
class CriterionDriver : public cuda::Driver<minimizer::Phase> {
  public:
    Verdict poll() { return poll_criteria_(0, frame, context); }
    void validate_components() const override {}
    cuda::Frame frame{};
    cuda::Context context{};
};

class Requirement : public cuda::Criterion {
  public:
    explicit Requirement(Verdict v) : value(v) {}
    std::string name() const override { return "requirement"; }
    bool contributes_to_convergence() const override { return true; }
    Verdict verdict(const cuda::LoopState&) override { return value; }
    Verdict value;
};

class BadGuard : public cuda::Criterion {
  public:
    std::string name() const override { return "bad_guard"; }
    Verdict verdict(const cuda::LoopState&) override {
        return Verdict::Converged;
    }
};

class CountedCriterion : public cuda::Criterion {
  public:
    std::string name() const override { return "counted_criterion"; }
    void build(const cuda::BuildContext&) override { ++builds; }
    void destroy(const cuda::DestroyContext&) override { ++destroys; }
    Verdict verdict(const cuda::LoopState&) override {
        return Verdict::Continue;
    }
    std::vector<DefaultBinding> default_bindings() const override {
        return {make_binding(minimizer::Phase::convergence_check),
                make_binding(minimizer::Phase::end_of_step)};
    }
    int builds = 0, destroys = 0;
};

class MutatingCriterion : public cuda::Criterion {
  public:
    explicit MutatingCriterion(CriterionDriver& p) : driver(p) {}
    std::string name() const override { return "mutating_criterion"; }
    Verdict verdict(const cuda::LoopState&) override {
        driver.add_criterion(cuda::StopOnNaN{});
        return Verdict::Continue;
    }
    CriterionDriver& driver;
};

// ── Borrowed-execution probes ───────────────────────────────────────────────

class BorrowedProbe : public cuda::Component {
  public:
    explicit BorrowedProbe(std::string label) : label_(std::move(label)) {}
    std::string name() const override { return label_; }
    int frequency() const override { return every; }
    void build(const cuda::BuildContext& ctx) override {
        ++builds;
        runtime = &ctx.runtime;
        frame = &ctx.frame;
        if (fail_build)
            throw std::runtime_error("probe build failure");
    }
    void launch(const cuda::LaunchContext& ctx) override {
        ++launches;
        seen = ctx.runtime.exec;
        force_request = ctx.forces_requested;
        if (callback)
            callback();
        if (fail_launch)
            throw std::runtime_error("probe launch failure");
    }
    void destroy(const cuda::DestroyContext&) override { ++destroys; }
    int builds = 0, launches = 0, destroys = 0, every = 0;
    bool fail_build = false, fail_launch = false, force_request = true;
    cuda::Context* runtime = nullptr;
    cuda::Frame* frame = nullptr;
    cuda::ExecServices seen{};
    std::function<void()> callback;

  private:
    std::string label_;
};

class BorrowedNode : public cuda::Driver<evaluate::Phase>,
                     public cuda::DriverNode {
  public:
    void build_on(cuda::Context& ctx, cuda::Frame& frame) override {
        build_borrowed_(ctx, frame);
    }
    int run_nested_erased(cuda::Context& ctx, cuda::Frame& frame,
                          int) override {
        step_borrowed_(ctx, frame, iteration);
        ++iteration;
        return 1;
    }
    void destroy_on(cuda::Context& ctx, cuda::Frame& frame) override {
        destroy_borrowed_(ctx, frame);
    }
    int iteration = 0;

  protected:
    void validate_components() const override {}
};

// ── Device-decided loop probes ──────────────────────────────────────────────

__global__ void bump_counter(int* counter) { ++*counter; }
__global__ void vote_counter(const int* counter, int at, int* vote) {
    *vote = *counter >= at ? static_cast<int>(Verdict::Converged)
                           : static_cast<int>(Verdict::Continue);
}

/// One loop stage: increments a device counter.
class CounterStage : public cuda::Component {
  public:
    std::string name() const override { return "counter_stage"; }
    bool graph_capturable() const override { return capturable; }
    void launch(const cuda::LaunchContext& ctx) override {
        bump_counter<<<1, 1, 0,
                       static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            counter);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    int* counter = nullptr;
    bool capturable = true;
};

/// Converged on the device once the counter reaches `at` (baked into the
/// loop graph, hence part of the graph epoch).
class CounterConverged : public cuda::Criterion {
  public:
    std::string name() const override { return "counter_converged"; }
    bool contributes_to_convergence() const override { return true; }
    Verdict verdict(const cuda::LoopState&) override {
        throw std::logic_error("host verdict asked of a device criterion");
    }
    bool judges_on_device() const override { return true; }
    void enqueue_verdict(const cuda::LaunchContext& ctx, int* vote) override {
        vote_counter<<<1, 1, 0,
                       static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            counter, at, vote);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    void conclude(const cuda::LoopState& state) override {
        concluded = state.iteration;
    }
    std::uint64_t graph_epoch() const override {
        return static_cast<std::uint64_t>(at);
    }
    const int* counter = nullptr;
    int at = 0;
    BigInt concluded = -1;
};

// Declare after probes/nodes: cleanup must run while their borrowed addresses live.
struct Session {
    cuda::Backend backend;
    Session() { backend.init(); }
    ~Session() { backend.shutdown(); }
};

/// A borrowed node that runs its plan as a device-decided loop.
class LoopNode : public BorrowedNode {
  public:
    BigInt loop(cuda::Context& ctx, cuda::Frame& frame, BigInt budget) {
        return run_device_loop_(ctx, frame, budget);
    }
};

#if defined(ATV_HAS_EVALUATE) && defined(ATV_HAS_NEIGHBOR)                     \
    && defined(ATV_HAS_POTENTIALS)
void bind_nl(ATV::cuda::Evaluate& eval, ATV::cuda::NeighborList& nl) {
    eval.on(ATV::evaluate::Phase::evaluate).add_ref(nl, -10);
}
#endif

} // namespace

// ── build ───────────────────────────────────────────────────────────────────

TEST(Driver, BuildRetainsMountsAndRecompilesSamePlan) {
    ATV::cuda::Evaluate eval;
    LiveProbe a;
    LiveProbe b;
    eval.on(ATV::evaluate::Phase::evaluate).add_ref(a);
    eval.on(ATV::evaluate::Phase::evaluate).add_ref(b);
    eval.build();
    EXPECT_EQ(eval.mounted().size(), 5u);
    EXPECT_TRUE(eval.is_mounted(ATV::PluginIdentity{&a}));
    EXPECT_TRUE(eval.is_mounted(ATV::PluginIdentity{&b}));
    EXPECT_FALSE((ATV::PluginIdentity{&a} == ATV::PluginIdentity{&b}));

    const auto first = eval.plan();
    eval.build();
    const auto& second = eval.plan();
    ASSERT_EQ(first.slots.size(), second.slots.size());
    for (std::size_t s = 0; s < first.slots.size(); ++s) {
        ASSERT_EQ(first.slots[s].ops.size(), second.slots[s].ops.size());
        for (std::size_t o = 0; o < first.slots[s].ops.size(); ++o)
            EXPECT_EQ(first.slots[s].ops[o].component,
                      second.slots[s].ops[o].component);
    }
}

#if defined(ATV_HAS_EVALUATE) && defined(ATV_HAS_NEIGHBOR)                     \
    && defined(ATV_HAS_POTENTIALS)
TEST(Driver, BuildRejectsUnpairedLongRangeHalf) {
    {
        ATV::cuda::Evaluate eval;
        ATV::cuda::NeighborList nl{9.0};
        ATV::cuda::CoulLong real(/*alpha=*/0.3, /*cutoff=*/9.0);
        bind_nl(eval, nl);
        eval.on(ATV::evaluate::Phase::evaluate).add_ref(real);
        try {
            eval.build();
            FAIL() << "expected missing reciprocal partner";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("reciprocal-space partner"),
                      std::string::npos)
                << e.what();
        }
    }
    {
        ATV::cuda::Evaluate eval;
        ATV::cuda::KSpaceEwald rec(/*alpha=*/0.3);
        eval.on(ATV::evaluate::Phase::evaluate).add_ref(rec);
        try {
            eval.build();
            FAIL() << "expected missing real-space partner";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("real-space partner"),
                      std::string::npos)
                << e.what();
        }
    }
}

TEST(Driver, BuildAcceptsMatchedLongRangePair) {
    ATV::cuda::Evaluate eval;
    ATV::cuda::NeighborList nl{9.0};
    ATV::cuda::CoulLong real(/*alpha=*/0.3, /*cutoff=*/9.0);
    ATV::cuda::KSpaceEwald rec(/*alpha=*/0.3);
    bind_nl(eval, nl);
    eval.on(ATV::evaluate::Phase::evaluate).add_ref(real);
    eval.on(ATV::evaluate::Phase::evaluate).add_ref(rec);
    EXPECT_NO_THROW(eval.build());
}

TEST(Driver, BuildRejectsLongRangeAlphaMismatch) {
    ATV::cuda::Evaluate eval;
    ATV::cuda::NeighborList nl{9.0};
    ATV::cuda::CoulLong real(/*alpha=*/0.3, /*cutoff=*/9.0);
    ATV::cuda::KSpaceEwald rec(/*alpha=*/0.4);
    bind_nl(eval, nl);
    eval.on(ATV::evaluate::Phase::evaluate).add_ref(real);
    eval.on(ATV::evaluate::Phase::evaluate).add_ref(rec);
    try {
        eval.build();
        FAIL() << "expected alpha mismatch";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("alpha mismatch"),
                  std::string::npos)
            << e.what();
    }
}
#endif

// ── require_* (run by the presets' validate_components at build) ───────────

TEST(Driver, RequireEnergyOrForceAcceptsPotentialOrProbeOnlySource) {
    {
        ATV::cuda::Evaluate eval;
        StubProbeEnergy energy;
        eval.on(ATV::evaluate::Phase::evaluate).add_ref(energy);
        EXPECT_NO_THROW(eval.build());
    }
    {
        ATV::cuda::Evaluate eval;
        StubEnergyEvaluator energy;
        eval.on(ATV::evaluate::Phase::evaluate).add_ref(energy);
        EXPECT_NO_THROW(eval.build());
    }
    {
        ATV::cuda::minimizer::Minimize opt_driver;
        StubOptimizer opt;
        StubEnergyEvaluator energy;
        opt_driver.on(ATV::minimizer::Phase::search_direction).add_ref(opt);
        opt_driver.on(ATV::minimizer::Phase::force).add_ref(energy);
        EXPECT_NO_THROW(opt_driver.build());
    }
}

TEST(Driver, RequireEnergyOrForceAcceptsHfTaggedNode) {
    ATV::cuda::Evaluate eval;
    StubHFMethod hf;
    eval.on(ATV::evaluate::Phase::evaluate).add_ref(hf);
    EXPECT_NO_THROW(eval.build());
}

TEST(Driver, RequireEnergyOrForceRejectsBareComponent) {
    {
        ATV::cuda::Evaluate eval;
        StubBareInfra bare;
        eval.on(ATV::evaluate::Phase::evaluate).add_ref(bare);
        try {
            eval.build();
            FAIL() << "expected missing energy or force source";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("energy or force source"),
                      std::string::npos)
                << e.what();
        }
    }
    {
        ATV::cuda::Evaluate eval;
        StubImmutableInfra infra;
        eval.on(ATV::evaluate::Phase::prepare).add_ref(infra);
        try {
            eval.build();
            FAIL() << "expected throw — Evaluate missing Evaluator";
        } catch (const std::runtime_error& ex) {
            EXPECT_TRUE(message_mentions(ex, "energy or force source"))
                << ex.what();
        }
    }
    {
        ATV::cuda::minimizer::Minimize opt_driver;
        StubOptimizer opt;
        StubImmutableInfra infra;
        opt_driver.on(ATV::minimizer::Phase::search_direction).add_ref(opt);
        opt_driver.on(ATV::minimizer::Phase::end_of_step).add_ref(infra);
        try {
            opt_driver.build();
            FAIL()
                << "expected throw — Minimize missing Energy/Force evaluator";
        } catch (const std::runtime_error& e) {
            EXPECT_TRUE(message_mentions(e, "energy or force source"))
                << e.what();
        }
    }
}

TEST(Driver, RequireForceAcceptsPotentialOrProbeOnlyForce) {
    {
        ATV::cuda::md::MD md;
        StubIntegrator integ;
        StubProbeForce force;
        md.on(ATV::md::Phase::initial_integrate).add_ref(integ);
        md.on(ATV::md::Phase::force).add_ref(force);
        EXPECT_NO_THROW(md.build());
    }
    {
        ATV::cuda::md::MD md;
        VelocityVerletIntegrator integ;
        StubForceEvaluator force;
        md.on(ATV::md::Phase::initial_integrate).add_ref(integ);
        md.on(ATV::md::Phase::force).add_ref(force);
        EXPECT_NO_THROW(md.build());
    }
}

TEST(Driver, RequireForceRejectsSourceWithoutForce) {
    {
        ATV::cuda::md::MD md;
        StubIntegrator integ;
        StubProbeEnergy energy;
        md.on(ATV::md::Phase::initial_integrate).add_ref(integ);
        md.on(ATV::md::Phase::force).add_ref(energy);
        try {
            md.build();
            FAIL() << "expected missing force source";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("force source"),
                      std::string::npos)
                << e.what();
        }
    }
    {
        ATV::cuda::md::MD md;
        VelocityVerletIntegrator integ;
        StubImmutableInfra
            bare; // non-force component: MD still needs a Potential/HF
        md.on(ATV::md::Phase::initial_integrate).add_ref(integ);
        md.on(ATV::md::Phase::force).add_ref(bare);
        try {
            md.build();
            FAIL() << "expected throw — MD missing Force-capable evaluator";
        } catch (const std::runtime_error& e) {
            EXPECT_TRUE(message_mentions(e, "force source")) << e.what();
        }
    }
}

TEST(Driver, RequireIntegratorRejectsDriverWithoutIntegrator) {
    {
        ATV::cuda::md::MD md;
        StubProbeForce force;
        md.on(ATV::md::Phase::force).add_ref(force);
        try {
            md.build();
            FAIL();
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("Integrator"),
                      std::string::npos)
                << e.what();
        }
    }
    {
        ATV::cuda::md::MD md;
        StubForceEvaluator force;
        md.on(ATV::md::Phase::force).add_ref(force);
        try {
            md.build();
            FAIL() << "expected throw — MD missing Integrator";
        } catch (const std::runtime_error& e) {
            EXPECT_TRUE(message_mentions(e, "Integrator")) << e.what();
        }
    }
}

TEST(Driver, RequireOptimizerRejectsDriverWithoutOptimizer) {
    {
        ATV::cuda::minimizer::Minimize opt;
        StubProbeEnergy energy;
        opt.on(ATV::minimizer::Phase::force).add_ref(energy);
        try {
            opt.build();
            FAIL();
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("Optimizer"),
                      std::string::npos)
                << e.what();
        }
    }
    {
        ATV::cuda::minimizer::Minimize opt;
        StubForceEvaluator force;
        opt.on(ATV::minimizer::Phase::force).add_ref(force);
        try {
            opt.build();
            FAIL() << "expected throw — Minimize missing Optimizer";
        } catch (const std::runtime_error& e) {
            EXPECT_TRUE(message_mentions(e, "Optimizer")) << e.what();
        }
    }
}

// ── Categorical setters: PhaseKind gate ─────────────────────────────────────
// `on(phase).add` is explicit and is not gated. Cross-workflow default
// bindings are rejected when they arrive through `set_observer`.

TEST(Driver, SetEvaluatorAcceptsNestedElectronicMethod) {
    ATV::cuda::md::MD md;
    EXPECT_NO_THROW(md.set_evaluator(ATV::cuda::scf::SCF{2, 0.1, 1e-6, 100}));
}

TEST(Driver, SetObserverRejectsForeignKindBindings) {
    {
        ATV::cuda::Evaluate ev;
        try {
            ev.set_observer(ATV::cuda::md::VelocityVerlet{0.01});
            FAIL() << "expected throw — MD-kind default bindings registered "
                      "into a cuda::Evaluate driver";
        } catch (const std::runtime_error& e) {
            EXPECT_TRUE(message_mentions(e, "MD")) << e.what();
            EXPECT_TRUE(message_mentions(e, "Evaluate")) << e.what();
        }
    }
    {
        ATV::cuda::minimizer::Minimize opt;
        try {
            opt.set_observer(ATV::cuda::md::VelocityVerlet{0.01});
            FAIL() << "expected throw — MD-kind default bindings registered "
                      "into a cuda::Minimize driver";
        } catch (const std::runtime_error& e) {
            EXPECT_TRUE(message_mentions(e, "MD")) << e.what();
            EXPECT_TRUE(message_mentions(e, "Minimizer")) << e.what();
        }
    }
    {
        ATV::cuda::md::MD md;
        try {
            md.set_observer(EvaluateKindProbe{});
            FAIL() << "expected throw — Evaluate-kind default bindings "
                      "registered into an MD driver";
        } catch (const std::runtime_error& e) {
            EXPECT_TRUE(message_mentions(e, "Evaluate")) << e.what();
            EXPECT_TRUE(message_mentions(e, "MD")) << e.what();
        }
    }
}

// ── Criteria: add_criterion / poll_criteria_ ────────────────────────────────

TEST(Driver, AddCriterionRefBuildsAndDestroysOnceAcrossPhases) {
    CriterionDriver driver;
    CountedCriterion criterion;
    driver.add_criterion_ref(criterion);
    driver.build();
    cuda::Backend backend;
    backend.init();
    backend.load(driver.plan());
    backend.build_components();
    EXPECT_EQ(criterion.builds, 1);
    backend.destroy_components();
    EXPECT_EQ(criterion.destroys, 1);
    backend.shutdown();
    driver.unfix("counted_criterion");
    EXPECT_FALSE(driver.has_criterion());
    EXPECT_TRUE(driver.plan().components().empty());
}

TEST(Driver, PollCriteriaRequiresEveryConvergenceCriterion) {
    CriterionDriver p;
    p.add_criterion(Requirement{Verdict::Converged});
    p.add_criterion(Requirement{Verdict::Continue});
    EXPECT_EQ(p.poll(), Verdict::Continue);
    EXPECT_FALSE(p.converged());
}

TEST(Driver, PollCriteriaIgnoresContinuingGuardForSuccess) {
    CriterionDriver p;
    p.add_criterion(Requirement{Verdict::Converged});
    p.add_criterion(cuda::StopOnNaN{});
    EXPECT_EQ(p.poll(), Verdict::Converged);
}

TEST(Driver, PollCriteriaLetsStopOverrideConverged) {
    CriterionDriver p;
    p.add_criterion(Requirement{Verdict::Converged});
    p.add_criterion(Requirement{Verdict::Stop});
    EXPECT_EQ(p.poll(), Verdict::Stop);
    EXPECT_FALSE(p.converged());
}

TEST(Driver, PollCriteriaRejectsConvergedFromGuard) {
    CriterionDriver p;
    p.add_criterion(BadGuard{});
    EXPECT_THROW(p.poll(), std::logic_error);
}

TEST(Driver, PollCriteriaDoesNotConvergeWithoutConvergenceCriterion) {
    CriterionDriver p;
    p.add_criterion(cuda::StopOnNaN{});
    EXPECT_EQ(p.poll(), Verdict::Continue);
}

TEST(Driver, PollCriteriaRejectsStructuralMutation) {
    CriterionDriver driver;
    driver.add_criterion(MutatingCriterion{driver});
    EXPECT_THROW(driver.poll(), std::logic_error);
    EXPECT_NO_THROW(driver.add_criterion(cuda::StopOnNaN{}));
}

// ── unfix ───────────────────────────────────────────────────────────────────

TEST(Driver, UnfixUnmountsComponent) {
    ATV::cuda::md::MD md;
    StubIntegrator integ;
    StubProbeForce force;
    CountedObs obs;
    md.on(ATV::md::Phase::initial_integrate).add_ref(integ);
    md.on(ATV::md::Phase::force).add_ref(force);
    md.on(ATV::md::Phase::end_of_step).add_ref(obs);
    md.build();
    EXPECT_TRUE(md.is_mounted(ATV::PluginIdentity{&obs}));
    md.unfix("counted_obs");
    EXPECT_FALSE(md.is_mounted(ATV::PluginIdentity{&obs}));
}

TEST(Driver, UnfixLeavesComponentRemountable) {
    ATV::cuda::md::MD md;
    StubIntegrator integ;
    StubProbeForce force;
    CountedObs obs;
    md.on(ATV::md::Phase::initial_integrate).add_ref(integ);
    md.on(ATV::md::Phase::force).add_ref(force);
    md.on(ATV::md::Phase::end_of_step).add_ref(obs);
    md.build();
    md.unfix("counted_obs");
    md.on(ATV::md::Phase::end_of_step).add_ref(obs);
    EXPECT_NO_THROW(md.build());
    EXPECT_TRUE(md.is_mounted(ATV::PluginIdentity{&obs}));
}

TEST(Driver, UnfixRejectsUnknownName) {
    ATV::cuda::md::MD md;
    StubIntegrator integ;
    StubProbeForce force;
    md.on(ATV::md::Phase::initial_integrate).add_ref(integ);
    md.on(ATV::md::Phase::force).add_ref(force);
    md.build();
    try {
        md.unfix("no_such_plugin");
        FAIL() << "expected unknown-name how-to";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("no plugin named"),
                  std::string::npos)
            << e.what();
        EXPECT_NE(std::string(e.what()).find("mounted:"), std::string::npos)
            << e.what();
    }
}

TEST(Driver, UnfixRejectsRemovingLastForceSource) {
    ATV::cuda::md::MD md;
    StubIntegrator integ;
    StubProbeForce force;
    md.on(ATV::md::Phase::initial_integrate).add_ref(integ);
    md.on(ATV::md::Phase::force).add_ref(force);
    md.build();
    try {
        md.unfix("stub_probe_force");
        FAIL() << "expected missing force source";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("force source"), std::string::npos)
            << e.what();
    }
    EXPECT_FALSE(md.is_mounted(ATV::PluginIdentity{&force}));
}

TEST(Driver, UnfixRemovesCriterionBeforeBuild) {
    CriterionDriver driver;
    driver.add_criterion(cuda::StopOnNaN{});
    driver.unfix("stop_on_nan");
    EXPECT_FALSE(driver.has_criterion());
    EXPECT_TRUE(driver.plan().components().empty());
}

// ── Borrowed execution of a nested CUDA driver ──────────────────────────────

TEST(Driver, BuildBorrowedSharesParentLifecycleAndSchedule) {
    BorrowedProbe shared("shared"), periodic("periodic"), added("added");
    periodic.every = 2;
    BorrowedNode child;
    child.on(evaluate::Phase::evaluate).add_ref(shared);
    child.on(evaluate::Phase::evaluate).add_ref(periodic);
    auto slot = backend_traits<cuda::device_tag>::nested_slot(
        std::unique_ptr<BorrowedNode>{}, &child, 1, false, false);
    Session session;
    auto& backend = session.backend;
    Plan<cuda::Component> parent;
    parent.slots.resize(1);
    parent.slots[0].ops = {{&shared}, {slot.get()}};
    backend.load(parent);
    backend.build_components();
    EXPECT_EQ(shared.builds, 1);
    EXPECT_EQ(periodic.builds, 1);
    EXPECT_EQ(shared.runtime, &backend.context());
    EXPECT_EQ(shared.frame, &backend.frame());
    child.build_on(backend.context(), backend.frame());
    EXPECT_EQ(shared.builds, 1);

    backend.context().exec.forces_requested = false;
    backend.context().exec.trial_evaluation = true;
    backend.execute_phases(0, 0, 1);
    EXPECT_EQ(shared.launches, 2);
    EXPECT_EQ(periodic.launches, 1);
    EXPECT_FALSE(shared.force_request);
    EXPECT_TRUE(shared.seen.trial_evaluation);
    EXPECT_EQ(shared.seen.backend, &backend);

    child.on(evaluate::Phase::evaluate).add_ref(added);
    child.build_on(backend.context(), backend.frame());
    EXPECT_EQ(added.builds, 1);
    backend.execute_phases(1, 0, 1);
    EXPECT_EQ(shared.launches,
              4); // Parent plan was not replaced by child refresh.
    EXPECT_EQ(periodic.launches, 1);
    EXPECT_EQ(added.launches, 1);
    child.unfix("added");
    EXPECT_EQ(added.destroys, 1);
    backend
        .destroy_components(); // Reentrant child release through the same ledger.
    EXPECT_EQ(shared.destroys, 1);
    EXPECT_EQ(periodic.destroys, 1);
    EXPECT_EQ(added.destroys, 1);
    EXPECT_NO_THROW(child.destroy_on(backend.context(), backend.frame()));
}

TEST(Driver, BuildBorrowedRollsBackFailedBatchAndRetries) {
    BorrowedProbe stable("stable"), first("first"), failing("failing");
    BorrowedNode child;
    child.on(evaluate::Phase::evaluate).add_ref(stable);
    Session session;
    auto& ctx = session.backend.context();
    auto& frame = session.backend.frame();
    stable.fail_build = true;
    EXPECT_THROW(child.build_on(ctx, frame), std::runtime_error);
    EXPECT_EQ(stable.destroys, 1);
    EXPECT_NO_THROW(child.destroy_on(ctx, frame));
    stable.fail_build = false;
    child.build_on(ctx, frame);

    child.on(evaluate::Phase::evaluate).add_ref(first);
    child.on(evaluate::Phase::evaluate).add_ref(failing);
    failing.fail_build = true;
    EXPECT_THROW(child.build_on(ctx, frame), std::runtime_error);
    EXPECT_EQ(stable.builds, 2);
    EXPECT_EQ(stable.destroys, 1);
    EXPECT_EQ(first.destroys, 1);
    EXPECT_EQ(failing.destroys, 1);
    failing.fail_build = false;
    child.build_on(ctx, frame);
    EXPECT_EQ(first.builds, 2);
    EXPECT_EQ(failing.builds, 2);
    child.run_nested_erased(ctx, frame, 1);
    child.destroy_on(ctx, frame);
    EXPECT_EQ(stable.destroys, 2);
    EXPECT_EQ(first.destroys, 2);
    EXPECT_EQ(failing.destroys, 2);
}

TEST(Driver, BuildBorrowedBindsDriverToOneParent) {
    BorrowedProbe probe("probe");
    BorrowedNode child;
    child.on(evaluate::Phase::evaluate).add_ref(probe);
    Session session;
    auto& ctx = session.backend.context();
    auto& frame = session.backend.frame();
    cuda::Frame other_frame;
    EXPECT_THROW(child.build_on(ctx, other_frame), std::invalid_argument);
    child.build_on(ctx, frame);
    EXPECT_THROW({ BorrowedNode moved(std::move(child)); }, std::logic_error);
    Session other;
    EXPECT_THROW(child.build_on(other.backend.context(), other.backend.frame()),
                 std::logic_error);
    EXPECT_THROW(
        child.destroy_on(other.backend.context(), other.backend.frame()),
        std::logic_error);
    child.destroy_on(ctx, frame);
}

TEST(Driver, StepBorrowedRestoresMutationLockAfterException) {
    BorrowedProbe probe("probe"), added("added");
    BorrowedNode child;
    child.on(evaluate::Phase::evaluate).add_ref(probe);
    Session session;
    auto& ctx = session.backend.context();
    auto& frame = session.backend.frame();
    child.build_on(ctx, frame);
    probe.callback = [&] {
        EXPECT_THROW(child.unfix("probe"), std::runtime_error);
        EXPECT_THROW(child.on(evaluate::Phase::evaluate).add_ref(added),
                     std::logic_error);
    };
    probe.fail_launch = true;
    EXPECT_THROW(child.run_nested_erased(ctx, frame, 1), std::runtime_error);
    EXPECT_FALSE(*session.backend.mutation_lock());
    probe.fail_launch = false;
    EXPECT_NO_THROW(child.run_nested_erased(ctx, frame, 1));
    child.unfix("probe");
    EXPECT_EQ(probe.destroys, 1);
    child.destroy_on(ctx, frame);
}

// ── run_device_loop_ ────────────────────────────────────────────────────────

TEST(Driver, RunDeviceLoopEndsOnTheDeviceVerdict) {
    int* counter = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&counter, sizeof(int)));
    ATV_CUDA_CHECK(cudaMemset(counter, 0, sizeof(int)));
    {
        CounterStage stage;
        stage.counter = counter;
        CounterConverged converged;
        converged.counter = counter;
        converged.at = 3;
        LoopNode child;
        child.on(evaluate::Phase::evaluate).add_ref(stage);
        child.add_criterion_ref(converged);
        Session session;
        auto& ctx = session.backend.context();
        auto& frame = session.backend.frame();
        child.build_on(ctx, frame);
        EXPECT_EQ(child.loop(ctx, frame, 10), 3);
        EXPECT_TRUE(child.converged());
        EXPECT_EQ(converged.concluded, 2);
        // The cached graph replays: the counter already passed 3.
        EXPECT_EQ(child.loop(ctx, frame, 10), 1);
        EXPECT_TRUE(child.converged());
        // A new epoch re-captures; the budget ends the loop unconverged.
        converged.at = 1000;
        EXPECT_EQ(child.loop(ctx, frame, 5), 5);
        EXPECT_FALSE(child.converged());
        int host = 0;
        ATV_CUDA_CHECK(
            cudaMemcpy(&host, counter, sizeof(int), cudaMemcpyDeviceToHost));
        EXPECT_EQ(host, 9);
        child.destroy_on(ctx, frame);
    }
    cudaFree(counter);
}

TEST(Driver, RunDeviceLoopRefusesHostCriteriaAndUncapturableStages) {
    int* counter = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&counter, sizeof(int)));
    ATV_CUDA_CHECK(cudaMemset(counter, 0, sizeof(int)));
    {
        CounterStage stage;
        stage.counter = counter;
        Requirement host(Verdict::Continue);
        LoopNode child;
        child.on(evaluate::Phase::evaluate).add_ref(stage);
        child.add_criterion_ref(host);
        Session session;
        auto& ctx = session.backend.context();
        auto& frame = session.backend.frame();
        child.build_on(ctx, frame);
        EXPECT_THROW(child.loop(ctx, frame, 4), std::logic_error);
        child.destroy_on(ctx, frame);
    }
    {
        CounterStage stage;
        stage.counter = counter;
        stage.capturable = false;
        CounterConverged converged;
        converged.counter = counter;
        converged.at = 1;
        LoopNode child;
        child.on(evaluate::Phase::evaluate).add_ref(stage);
        child.add_criterion_ref(converged);
        Session session;
        auto& ctx = session.backend.context();
        auto& frame = session.backend.frame();
        child.build_on(ctx, frame);
        EXPECT_THROW(child.loop(ctx, frame, 4), std::logic_error);
        // The failed capture left the stream usable.
        stage.capturable = true;
        EXPECT_EQ(child.loop(ctx, frame, 4), 1);
        child.destroy_on(ctx, frame);
    }
    cudaFree(counter);
}
