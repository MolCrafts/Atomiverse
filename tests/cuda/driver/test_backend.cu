/// @file tests/cuda/driver/test_backend.cu
/// @brief Unit tests of `cuda::Backend` (cuda/driver/backend.cuh, implemented
///        in src/cuda/driver/driver.cu): kernel dispatch through a loaded
///        Plan (`step`, `run`), the force / stress request each launch sees
///        (`execute_phases`, `prepare_run`), the evaluation-history
///        transaction of one physical step, the profile sites of a nested
///        driver slot and of graph-replayed steps, in-place refresh of host inputs (`refresh_inputs`), and the
///        per-step energy / virial demand of consumers and of the report step,
///        step graphs kept across a reload (`load`), and the allocation and
///        transfer counters of the profile.

#include <cstdlib>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/evaluation_history.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/respa.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/driver/backend_traits.cuh"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#if defined(ATV_HAS_MD) && defined(ATV_HAS_NEIGHBOR) && defined(ATV_HAS_POTENTIALS)
#include "atomiverse/cuda/component/observer.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#endif

using namespace ATV;

namespace
{

// ── Kernel-dispatch probes ──────────────────────────────────────────────────

/// @brief Fixed-point word of a 1 eV/Angstrom force (`precision.cuh`).
/// @return Encoded word; AddOne adds it once per launch.
cuda::fixed_t unit_force_word()
{
    cuda::fixed_t word{};
    cuda::encode_force(1.0, word);
    return word;
}

/// @brief Host image of one AddOne launch [eV/Angstrom] computed
/// with the same codec as the device.
/// @return Decoded unit force.
double unit_force() { return cuda::decode_force<double>(unit_force_word()); }

__global__ void add_one_k(cuda::fixed_t* fx, cuda::fixed_t* fy, cuda::fixed_t* fz, cuda::fixed_t one,
                          cuda::ForceFault* fault, const int* n_ptr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < *n_ptr)
    {
        cuda::add_fixed(fx, idx, one, fault);
        cuda::add_fixed(fy, idx, one, fault);
        cuda::add_fixed(fz, idx, one, fault);
    }
}

class AddOne : public cuda::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "add_one"; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        auto& frame = ctx.frame;
        int block = 256;
        int grid = (ctx.frame.n_atoms() + block - 1) / block;
        grid = std::max(grid, 1);
        add_one_k<<<grid, block, 0, stream>>>(frame.atoms.fx, frame.atoms.fy, frame.atoms.fz, unit_force_word(),
                                              frame.force_fault, frame.atoms.d_size);
    }
};

__global__ void double_vel_k(cuda::mixed_t* vx, const int* n_ptr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < *n_ptr)
        vx[idx] *= static_cast<cuda::mixed_t>(2);
}

__global__ void level_force_k(cuda::fixed_t* force, cuda::ForceFault* fault, double value)
{
    cuda::store_force(force, 0, value, fault);
}

class LevelForce : public cuda::Component
{
  public:
    LevelForce(md::RespaTerm term, double value) : term_(term), value_(value) {}
    [[nodiscard]] std::string name() const override { return "level_force"; }
    [[nodiscard]] std::optional<md::RespaTerm> respa_term() const override { return term_; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        level_force_k<<<1, 1, 0, stream>>>(ctx.frame.atoms.fz, ctx.frame.force_fault, value_);
    }

  private:
    md::RespaTerm term_;
    double value_;
};

class DoubleVel : public cuda::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "double_vel"; }
    [[nodiscard]] Scheduling scheduling() const override { return Scheduling::deferrable; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        auto& frame = ctx.frame;
        int block = 256;
        int grid = (ctx.frame.n_atoms() + block - 1) / block;
        grid = std::max(grid, 1);
        double_vel_k<<<grid, block, 0, stream>>>(frame.atoms.vx, frame.atoms.d_size);
    }
};

class FreqDoubler : public cuda::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "freq_doubler"; }
    [[nodiscard]] int frequency() const override { return 3; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        auto& frame = ctx.frame;
        int block = 256;
        int grid = (ctx.frame.n_atoms() + block - 1) / block;
        grid = std::max(grid, 1);
        double_vel_k<<<grid, block, 0, stream>>>(frame.atoms.vx, frame.atoms.d_size);
    }
};

/// AddOne that joins step graphs and counts its host-side launches: a
/// replayed step does not call `launch`.
class CapturedAddOne : public AddOne
{
  public:
    [[nodiscard]] std::string name() const override { return "captured_add_one"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        ++host_launches;
        AddOne::launch(ctx);
    }
    int host_launches = 0;
};

// ── Request probes ──────────────────────────────────────────────────────────

class RequestProbe : public cuda::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "request_probe"; }
    [[nodiscard]] bool provides_force() const override { return true; }
    [[nodiscard]] std::uint64_t graph_epoch() const override { return epoch; }
    std::uint64_t epoch = 0;
    void launch(const cuda::LaunchContext& ctx) override
    {
        observed = {nullptr, ctx.forces_requested, ctx.stress_requested, ctx.initializing_forces, ctx.trial_evaluation};
        ++calls;
        if (fail)
            throw std::runtime_error("injected dispatch failure");
    }
    cuda::ExecServices observed{};
    int calls = 0;
    bool fail = false;
};

class HistoryProbe : public cuda::Component, public EvaluationHistory
{
  public:
    [[nodiscard]] std::string name() const override { return "history_probe"; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        auto& transaction = *ctx.runtime.exec.evaluation_transaction;
        EvaluationTransaction::Scope borrowed(transaction);
        transaction.enlist(*this);
        pending = true;
        borrowed.accept();
        EXPECT_EQ(commits, 0);
    }
    void commit_evaluation() noexcept override
    {
        pending = false;
        ++commits;
    }
    void discard_evaluation() noexcept override
    {
        pending = false;
        ++discards;
    }
    bool pending = false;
    int commits = 0, discards = 0;
};

// ── Nested-driver probes ────────────────────────────────────────────────────

class BorrowedProbe : public cuda::Component
{
  public:
    explicit BorrowedProbe(std::string label) : label_(std::move(label)) {}
    [[nodiscard]] std::string name() const override { return label_; }
    void launch(const cuda::LaunchContext& /*ctx*/) override
    {
        ++launches;
        if (fail_launch)
            throw std::runtime_error("probe launch failure");
    }
    int launches = 0;
    bool fail_launch = false;
    std::string label_;
};

class BorrowedNode : public cuda::Driver<evaluate::Phase>, public cuda::DriverNode
{
  public:
    void build_on(cuda::Context& ctx, cuda::Frame& frame) override { build_borrowed_(ctx, frame); }
    BigInt run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, BigInt /*budget*/) override
    {
        step_borrowed_(ctx, frame, iteration);
        ++iteration;
        return 1;
    }
    void destroy_on(cuda::Context& ctx, cuda::Frame& frame) override { destroy_borrowed_(ctx, frame); }
    int iteration = 0;

  protected:
    void validate_components() const override {}
};

// Declare after probes/nodes: cleanup must run while their borrowed addresses live.
struct Session
{
    cuda::Backend backend;
    Session() { backend.init(); }
    ~Session() { backend.shutdown(); }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
};

// ── Release probe ───────────────────────────────────────────────────────────

class FailingRelease : public cuda::Component
{
  public:
    explicit FailingRelease(std::string label) : label_(std::move(label)) {}
    [[nodiscard]] std::string name() const override { return label_; }
    void launch(const cuda::LaunchContext& /*ctx*/) override {}
    void destroy(const cuda::DestroyContext& /*ctx*/) override
    {
        ++destroys_;
        throw std::runtime_error("release of " + label_);
    }
    [[nodiscard]] int destroys() const { return destroys_; }

  private:
    std::string label_;
    int destroys_ = 0;
};

// ── Input-refresh probe ─────────────────────────────────────────────────────

class InputProbe : public cuda::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "input_probe"; }
    void build(const cuda::BuildContext& /*ctx*/) override { ++builds; }
    void launch(const cuda::LaunchContext& /*ctx*/) override { ++launches; }
    void destroy(const cuda::DestroyContext& /*ctx*/) override { ++destroys; }
    [[nodiscard]] bool supports_input_changes(InputChange changes) const override
    {
        return identity || Component::supports_input_changes(changes);
    }
    void invalidate_inputs(InputChange changes, const cuda::BuildContext& /*unused*/) override
    {
        ++invalidations;
        seen = changes;
        if (fail)
        {
            fail = false;
            throw std::runtime_error("input cache refresh failure");
        }
    }
    bool identity = false, fail = false;
    int builds = 0, launches = 0, destroys = 0, invalidations = 0;
    InputChange seen = InputChange::None;
};

Plan<cuda::Component> input_plan(InputProbe& probe)
{
    Plan<cuda::Component> plan;
    plan.kind = PhaseKind::MD;
    plan.slots.push_back({slot_of(md::Phase::force), {{&probe}}});
    return plan;
}

// ── Per-step evaluation demand (LAMMPS `ev_set`) ────────────────────────────

#if defined(ATV_HAS_MD) && defined(ATV_HAS_NEIGHBOR) && defined(ATV_HAS_POTENTIALS)
/// Host-only probe: records the step's evaluation flags; demands what the
/// test configures.
class DemandProbe : public cuda::Observer
{
  public:
    struct Seen
    {
        BigInt step;
        bool energy, virial;
    };
    DemandProbe(cuda::EvaluationDemand demand, std::shared_ptr<std::vector<Seen>> seen)
        : demand_(demand), seen_(std::move(seen))
    {
    }
    [[nodiscard]] std::string name() const override { return "demand_probe"; }
    [[nodiscard]] cuda::EvaluationDemand demand() const override { return demand_; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        seen_->push_back({ctx.step, ctx.energy_requested, ctx.stress_requested});
    }

  private:
    cuda::EvaluationDemand demand_;
    std::shared_ptr<std::vector<Seen>> seen_;
};

/// Records the kinetic energy of every step it runs on, and says whether it
/// reads it.
class KineticProbe : public cuda::Observer
{
  public:
    KineticProbe(KineticAccess access, int every, std::shared_ptr<std::vector<double>> seen)
        : access_(access), every_(every), seen_(std::move(seen))
    {
    }
    [[nodiscard]] std::string name() const override { return "kinetic_probe"; }
    [[nodiscard]] KineticAccess kinetic_access() const override { return access_; }
    [[nodiscard]] int frequency() const override { return every_; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        double value = 0;
        ATV_CUDA_CHECK(cudaMemcpyAsync(&value, &ctx.frame.scalars->kinetic, sizeof(value), cudaMemcpyDeviceToHost,
                                       static_cast<cudaStream_t>(ctx.runtime.stream)));
        ATV_CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.runtime.stream)));
        seen_->push_back(value);
    }

  private:
    KineticAccess access_;
    int every_;
    std::shared_ptr<std::vector<double>> seen_;
};

cpu::Frame make_lattice()
{
    const int side = 6;
    const int n = side * side * side;
    const double spacing = 3.9;
    cpu::Frame frame(n);
    int i = 0;
    for (int x = 0; x < side; ++x)
    {
        for (int y = 0; y < side; ++y)
        {
            for (int z = 0; z < side; ++z, ++i)
            {
                frame.span(kAtom_x)[i] = (x + 0.5) * spacing;
                frame.span(kAtom_y)[i] = (y + 0.5) * spacing;
                frame.span(kAtom_z)[i] = (z + 0.5) * spacing + 0.1 * (x % 2);
                frame.span(kAtom_mass)[i] = 39.948;
                frame.span(kAtom_type)[i] = 0;
                frame.span(kAtom_tag)[i] = i;
                frame.span(kAtom_vx)[i] = 0.002 * ((i * 7) % 5 - 2);
                frame.span(kAtom_vy)[i] = 0.002 * ((i * 3) % 5 - 2);
                frame.span(kAtom_vz)[i] = 0.002 * ((i * 11) % 5 - 2);
            }
        }
    }
    frame.box = cpu::Box::cubic(side * spacing);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    return frame;
}

constexpr double kEps = 0.0104, kSigma = 3.4, kCutoff = 8.5;

#endif

} // namespace

// ── step / run ──────────────────────────────────────────────────────────────

TEST(Backend, PrepareRunRejectsOverflowOnlyInSumOfRespaLevels)
{
    for (double sign : {-1., 1.})
    {
        SCOPED_TRACE(sign);
        constexpr double outer_force = 1.5e6;
        cpu::Frame frame(1);
        frame.span(kAtom_mass)[0] = 1.;
        frame.span(kAtom_tag)[0] = 41;
        frame.box = cpu::Box::cubic(10.);
        md::Respa schedule({2});
        LevelForce inner(md::RespaTerm::bond, sign * 1.e6);
        LevelForce outer(md::RespaTerm::pair, sign * outer_force);
        PlanBuilder<cuda::Component> builder;
        builder.add({slot_of(md::Phase::force), 0, &inner});
        builder.add({slot_of(md::Phase::force), 1, &outer});
        auto plan = builder.build(slot_count<md::Phase>());
        plan.kind = PhaseKind::MD;
        Session session;
        auto& backend = session.backend;
        backend.materialize(frame);
        backend.context().md.respa = &schedule;
        backend.load(plan);
        backend.build_components();
        backend.prepare_run(0);
        backend.sync();
        cuda::fixed_t retained{};
        cuda::fixed_t last_level{};
        ASSERT_TRUE(cuda::encode_force(sign * outer_force, last_level));
        ASSERT_EQ(cudaMemcpy(&retained, backend.frame().atoms.fz, sizeof(retained), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(retained, last_level);
        try
        {
            cuda::throw_if_force_fault(backend.frame());
            FAIL() << "Two representable levels overflow their sum";
        }
        catch (const std::runtime_error& e)
        {
            const std::string message = e.what();
            EXPECT_NE(message.find("fixed-point force sum"), std::string::npos);
            EXPECT_NE(message.find("atom tag 41,"), std::string::npos);
            EXPECT_NE(message.find("step 0."), std::string::npos) << message;
        }
    }
}

TEST(Backend, StepLaunchesPlannedKernel)
{
    cpu::Frame frame(32);
    {
        auto mass = frame.span(kAtom_mass);
        for (int i = 0; i < 32; ++i)
            mass[i] = 1.0;
    }
    frame.box = cpu::Box::cubic(10.0);

    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);

    AddOne adder;
    PlanBuilder<cuda::Component> builder;
    builder.add({0, 0, &adder});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    backend.load(plan);

    cuda::BuildContext bctx{backend.context(), backend.frame()};
    adder.build(bctx);

    backend.step(0);
    backend.sync();

    cuda::DestroyContext dctx{backend.context(), backend.frame()};
    adder.destroy(dctx);

    cuda::to_cpu(backend.frame(), frame);
    {
        auto fx = frame.span(kAtom_fx);
        for (int i = 0; i < 32; ++i)
            EXPECT_DOUBLE_EQ(fx[i], unit_force());
    }

    backend.shutdown();
}

TEST(Backend, StepRunsBlockingAndDeferrableComponents)
{
    cpu::Frame frame(32);
    {
        auto mass = frame.span(kAtom_mass);
        auto vx = frame.span(kAtom_vx);
        for (int i = 0; i < 32; ++i)
        {
            mass[i] = 1.0;
            vx[i] = 1.0;
        }
    }
    frame.box = cpu::Box::cubic(10.0);

    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);

    AddOne adder;
    DoubleVel doubler;

    PlanBuilder<cuda::Component> builder;
    builder.add({ATV::slot_of(md::Phase::force), 0, &adder});
    builder.add({ATV::slot_of(md::Phase::end_of_step), 0, &doubler});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    backend.load(plan);

    cuda::BuildContext bctx{backend.context(), backend.frame()};
    adder.build(bctx);
    doubler.build(bctx);

    backend.step(0);
    backend.sync();

    cuda::DestroyContext dctx{backend.context(), backend.frame()};
    adder.destroy(dctx);
    doubler.destroy(dctx);

    cuda::to_cpu(backend.frame(), frame);
    {
        auto fx = frame.span(kAtom_fx);
        auto vx = frame.span(kAtom_vx);
        for (int i = 0; i < 32; ++i)
        {
            EXPECT_DOUBLE_EQ(fx[i], unit_force());
            EXPECT_DOUBLE_EQ(vx[i], 2.0);
        }
    }

    backend.shutdown();
}

namespace
{
// Graph replay of MD steps is a choice on HIP and always on for CUDA.
struct GraphReplay
{
    // NOLINTNEXTLINE(concurrency-mt-unsafe): no other thread reads the environment
    GraphReplay() { setenv("ATV_HIP_MD_GRAPHS", "1", 1); }
    // NOLINTNEXTLINE(concurrency-mt-unsafe): no other thread reads the environment
    ~GraphReplay() { unsetenv("ATV_HIP_MD_GRAPHS"); }
    GraphReplay(const GraphReplay&) = delete;
    GraphReplay& operator=(const GraphReplay&) = delete;
};
} // namespace

TEST(Backend, StepRecordsComponentSitesOfGraphedSteps)
{
    const GraphReplay replay;
    cpu::Frame frame(32);
    {
        auto mass = frame.span(kAtom_mass);
        for (int i = 0; i < 32; ++i)
            mass[i] = 1.0;
    }
    frame.box = cpu::Box::cubic(10.0);
    cuda::Backend backend;
    backend.enable_profiling(ProfileLevel::components);
    backend.init();
    backend.materialize(frame);
    CapturedAddOne adder;
    PlanBuilder<cuda::Component> builder;
    builder.add({ATV::slot_of(md::Phase::force), 0, &adder});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    plan.kind = PhaseKind::MD; // MD steps replay graph segments
    backend.load(plan);
    constexpr int kSteps = 12;
    for (int s = 0; s < kSteps; ++s)
        backend.step(s);
    backend.retrieve(frame);
    // Captured once per ring instance, replayed for the remaining steps.
    EXPECT_LT(adder.host_launches, kSteps);
    const Profile& profile = backend.profile();
    std::uint64_t calls = 0;
    std::uint64_t launches = 0;
    for (std::size_t i = 0; i < profile.size(); ++i)
    {
        if (profile.key(static_cast<SiteId>(i)).component == "captured_add_one")
        {
            const auto id = static_cast<SiteId>(i);
            calls += profile.stat(id).calls;
            launches += profile.metrics(id)[static_cast<std::size_t>(Metric::launches)];
        }
    }
    EXPECT_EQ(calls, static_cast<std::uint64_t>(kSteps));
    // Host enqueues are counted apart from timed calls: replays add none.
    EXPECT_LT(launches, calls);
    EXPECT_EQ(profile.dropped_samples(), 0u);
    EXPECT_EQ(profile.steps(), kSteps);
    // Every replay ran: the initial force evaluation plus one per step.
    auto fx = frame.span(kAtom_fx);
    EXPECT_DOUBLE_EQ(fx[0], (kSteps + 1) * unit_force());
    backend.shutdown();
}

#ifndef ATV_GPU_HIP
TEST(Backend, StepProfilesBothForceSchedulesAndTheSelectedReplay)
{
    class RealForce final : public CapturedAddOne
    {
      public:
        [[nodiscard]] ForceAccess force_access() const override { return ForceAccess::listed_force; }
    };
    class Mesh final : public CapturedAddOne
    {
      public:
        [[nodiscard]] ForceAccess force_access() const override { return ForceAccess::force; }
        [[nodiscard]] std::string name() const override { return "mesh"; }
        void launch(const cuda::LaunchContext& ctx) override
        {
            forks += ctx.concurrent_force;
            ATV_PROFILE_SCOPE(ctx, "interpolation");
            CapturedAddOne::launch(ctx);
        }
        int forks = 0;
    };

    for (const auto level : {ProfileLevel::components, ProfileLevel::scopes, ProfileLevel::trace})
    {
        cpu::Frame frame(1);
        frame.span(kAtom_mass)[0] = 1;
        frame.box = cpu::Box::cubic(10.0);
        RealForce real;
        Mesh mesh;
        PlanBuilder<cuda::Component> builder;
        builder.add({ATV::slot_of(md::Phase::force), 0, &real});
        builder.add({ATV::slot_of(md::Phase::force), 1, &mesh});
        auto plan = builder.build(ATV::slot_count<md::Phase>());
        plan.kind = PhaseKind::MD;
        cuda::Backend backend;
        backend.enable_profiling(level);
        backend.init();
        backend.materialize(frame);
        backend.load(plan);
        // Finish all paired samples, then replay every slot of the winner.
        constexpr int kTrials = 2 * 64;
        constexpr int kSteps = kTrials + cuda::GraphRing::kDepth;
        for (int s = 0; s < kTrials; ++s)
            backend.step(s);
        backend.sync();
        for (int s = kTrials; s < kSteps; ++s)
            backend.step(s);
        backend.retrieve(frame);
        EXPECT_EQ(mesh.forks, cuda::GraphRing::kDepth);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 2 * (kSteps + 1) * unit_force());
        const Profile& profile = backend.profile();
        auto calls = [&](const char* name, const char* scope) {
            std::uint64_t total = 0;
            for (std::size_t i = 0; i < profile.size(); ++i)
            {
                const auto id = static_cast<SiteId>(i);
                const auto key = profile.key(id);
                if (key.component == name && key.scope == scope)
                    total += profile.stat(id).calls;
            }
            return total;
        };
        EXPECT_EQ(calls("captured_add_one", ""), kSteps);
        EXPECT_EQ(calls("mesh", ""), kSteps);
        EXPECT_EQ(calls("mesh", "interpolation"), level >= ProfileLevel::scopes ? kSteps : 0);
        EXPECT_EQ(profile.dropped_samples(), 0u);
        backend.shutdown();
    }
}
#endif

TEST(Backend, LoadKeepsStepGraphsOfUnchangedBindings)
{
    const GraphReplay replay;
    cpu::Frame frame(32);
    {
        auto mass = frame.span(kAtom_mass);
        for (int i = 0; i < 32; ++i)
            mass[i] = 1.0;
    }
    frame.box = cpu::Box::cubic(10.0);
    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);
    CapturedAddOne adder;
    PlanBuilder<cuda::Component> builder;
    builder.add({ATV::slot_of(md::Phase::force), 0, &adder});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    plan.kind = PhaseKind::MD;
    backend.load(plan);
    constexpr int kSteps = 6;
    for (int s = 0; s < kSteps; ++s)
        backend.step(s);
    const int captured = adder.host_launches;
    // A continued run() reloads its rebuilt Plan: the same bindings replay
    // the graphs captured before, with no capture (no host launch).
    auto again = builder.build(ATV::slot_count<md::Phase>());
    again.kind = PhaseKind::MD;
    backend.load(again);
    for (int s = kSteps; s < 2 * kSteps; ++s)
        backend.step(s);
    backend.retrieve(frame);
    EXPECT_EQ(adder.host_launches, captured);
    auto fx = frame.span(kAtom_fx);
    EXPECT_DOUBLE_EQ(fx[0], (2 * kSteps + 1) * unit_force());
    backend.shutdown();
}

TEST(Backend, LoadInvalidatesInitialForceOnChangedKernelArgument)
{
    RequestProbe probe;
    Plan<cuda::Component> plan;
    plan.kind = PhaseKind::MD;
    plan.slots.push_back({slot_of(md::Phase::force), {{&probe}}});
    cuda::Backend backend;
    backend.load(plan);
    backend.prepare_run();
    ASSERT_EQ(probe.calls, 1);
    ++probe.epoch;
    backend.load(plan);
    backend.prepare_run();
    EXPECT_EQ(probe.calls, 2);
    EXPECT_TRUE(probe.observed.initializing_forces);
}

TEST(Backend, BuildPlanCountsComponentAllocationsOnItsSite)
{
    class Allocating : public AddOne
    {
      public:
        [[nodiscard]] std::string name() const override { return "allocating"; }
        void build(const cuda::BuildContext& /*ctx*/) override
        {
            ATV_CUDA_CHECK(cuda::device_malloc(&a_, 256));
            ATV_CUDA_CHECK(cuda::device_malloc(&b_, 64));
        }
        void destroy(const cuda::DestroyContext& /*ctx*/) override
        {
            cudaFree(a_);
            cudaFree(b_);
        }

      private:
        double* a_ = nullptr;
        double* b_ = nullptr;
    } allocating;
    cpu::Frame frame(8);
    frame.box = cpu::Box::cubic(10.0);
    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);
    PlanBuilder<cuda::Component> builder;
    builder.add({ATV::slot_of(md::Phase::force), 0, &allocating});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    backend.load(plan);
    backend.build_components();
    const Profile& profile = backend.profile();
    bool found = false;
    for (std::size_t i = 0; i < profile.size(); ++i)
    {
        const auto id = static_cast<SiteId>(i);
        if (profile.key(id).component != "allocating")
            continue;
        found = true;
        const auto& m = profile.metrics(id);
        EXPECT_EQ(m[static_cast<std::size_t>(Metric::allocations)], 2u);
        EXPECT_EQ(m[static_cast<std::size_t>(Metric::allocation_bytes)], 320u);
    }
    EXPECT_TRUE(found);
    backend.destroy_components();
    backend.shutdown();
}

TEST(Backend, StepCountsFaultWordCopiesOnRuntimeSite)
{
    cpu::Frame frame(8);
    {
        auto mass = frame.span(kAtom_mass);
        for (int i = 0; i < 8; ++i)
            mass[i] = 1.0;
    }
    frame.box = cpu::Box::cubic(10.0);
    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);
    AddOne adder;
    PlanBuilder<cuda::Component> builder;
    builder.add({ATV::slot_of(md::Phase::force), 0, &adder});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    plan.kind = PhaseKind::MD;
    backend.load(plan);
    for (int s = 0; s < 3; ++s) // the fault word is polled on step 0 only
        backend.step(s);
    backend.retrieve(frame);
    const Profile& profile = backend.profile();
    std::uint64_t bytes = 0;
    for (std::size_t i = 0; i < profile.size(); ++i)
    {
        if (profile.key(static_cast<SiteId>(i)).path() == "md/runtime/fault_poll")
            bytes += profile.metrics(static_cast<SiteId>(i))[static_cast<std::size_t>(Metric::bytes_d2h)];
    }
    EXPECT_EQ(bytes, sizeof(unsigned));
    backend.shutdown();
}

TEST(Backend, StepCommitsHistoryOnlyOnCompleteStep)
{
    HistoryProbe history;
    RequestProbe trailing;
    Plan<cuda::Component> plan;
    plan.slots.push_back({0, {{&history}, {&trailing}}});
    cuda::Backend backend;
    backend.init();
    backend.load(plan);
    trailing.fail = true;
    EXPECT_THROW(backend.step(0), std::runtime_error);
    EXPECT_EQ(history.commits, 0);
    EXPECT_EQ(history.discards, 1);
    EXPECT_FALSE(history.pending);
    EXPECT_FALSE(backend.evaluation_transaction().active());
    trailing.fail = false;
    EXPECT_NO_THROW(backend.step(1));
    EXPECT_EQ(history.commits, 1);
    EXPECT_FALSE(history.pending);
    EXPECT_FALSE(backend.evaluation_transaction().active());
    backend.shutdown();
}

TEST(Backend, RunHonoursComponentFrequency)
{
    cpu::Frame frame(32);
    {
        auto mass = frame.span(kAtom_mass);
        auto vx = frame.span(kAtom_vx);
        for (int i = 0; i < 32; ++i)
        {
            mass[i] = 1.0;
            vx[i] = 1.0;
        }
    }
    frame.box = cpu::Box::cubic(10.0);

    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);

    FreqDoubler freq;
    PlanBuilder<cuda::Component> builder;
    builder.add({ATV::slot_of(md::Phase::end_of_step), 0, &freq});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    backend.load(plan);

    cuda::BuildContext bctx{backend.context(), backend.frame()};
    freq.build(bctx);

    backend.run(6);
    backend.sync();

    cuda::DestroyContext dctx{backend.context(), backend.frame()};
    freq.destroy(dctx);

    cuda::to_cpu(backend.frame(), frame);
    {
        auto vx = frame.span(kAtom_vx);
        for (int i = 0; i < 32; ++i)
            EXPECT_DOUBLE_EQ(vx[i], 4.0);
    }

    backend.shutdown();
}

// ── Per-step evaluation demand: a step evaluates what a consumer's cadence
//    asks for, the reported final step always evaluates the energy, and the
//    retrieved energy is that of the final state (driven through cuda::md::MD).

#if defined(ATV_HAS_MD) && defined(ATV_HAS_NEIGHBOR) && defined(ATV_HAS_POTENTIALS)
TEST(Backend, StepRequestsEnergyAndVirialOnConsumerCadenceAndReportStep)
{
    auto frame = make_lattice();
    auto seen = std::make_shared<std::vector<DemandProbe::Seen>>();
    cuda::md::MD sim;
    sim.set_neighbor(cuda::NeighborList{kCutoff});
    sim.set_evaluator(cuda::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_integrator(cuda::md::VelocityVerlet{1.0});
    // Energy every 3 steps; a second consumer wants the virial every 4.
    sim.on(md::Phase::end_of_step)
        .add(DemandProbe{{true, false, 3}, seen}, 50)
        .add(DemandProbe{{false, true, 4}, std::make_shared<std::vector<DemandProbe::Seen>>()}, 51);
    sim.build();
    sim.run(frame, 10); // steps 0..9; 9 is the report step
    ASSERT_EQ(seen->size(), 10u);
    for (const auto& s : *seen)
    {
        EXPECT_EQ(s.energy, s.step % 3 == 0 || s.step == 9) << s.step;
        // The report step also evaluates the virial: someone demands it.
        EXPECT_EQ(s.virial, s.step % 4 == 0 || s.step == 9) << s.step;
    }
}

TEST(Backend, StepComputesKineticEnergyWhereAnOperationCanReadIt)
{
    using Access = cuda::Component::KineticAccess;
    using Values = std::vector<double>;
    auto run = [](bool readers, const std::shared_ptr<Values>& all, const std::shared_ptr<Values>& same_step,
                  const std::shared_ptr<Values>& next_step) {
        auto frame = make_lattice();
        cuda::md::MD sim;
        sim.set_neighbor(cuda::NeighborList{kCutoff});
        sim.set_evaluator(cuda::PairLJCut{kEps, kSigma, kCutoff});
        sim.set_integrator(cuda::md::VelocityVerlet{1.0});
        sim.on(md::Phase::end_of_step).add(KineticProbe{readers ? Access::none : Access::reads, 0, all}, 50);
        if (readers)
        {
            sim.on(md::Phase::end_of_step).add(KineticProbe{Access::reads, 4, same_step}, 51);
            sim.on(md::Phase::initial_integrate).add(KineticProbe{Access::reads, 5, next_step}, 0);
        }
        sim.build();
        sim.run(frame, 12);
        return frame.meta.get(kKinetic);
    };
    auto every = std::make_shared<Values>();
    const double reference = run(false, every, nullptr, nullptr);
    auto sparse = std::make_shared<Values>();
    auto same_step = std::make_shared<Values>();
    auto next_step = std::make_shared<Values>();
    const double reported = run(true, sparse, same_step, next_step);

    // Read at the end of steps 0, 4 and 8 and at the start of steps 5 and
    // 10; step 11 is the reported one.
    ASSERT_EQ(every->size(), 12u);
    ASSERT_EQ(sparse->size(), 12u);
    for (const int step : {0, 4, 8, 9, 11})
    {
        EXPECT_GT((*every)[step], 0) << step;
        EXPECT_NEAR((*sparse)[step], (*every)[step], 1e-6 * (*every)[step]) << step;
    }
    for (const int step : {1, 2, 3, 5, 6, 7, 10})
        EXPECT_EQ((*sparse)[step], 0) << step;
    EXPECT_EQ(*same_step, (Values{(*sparse)[0], (*sparse)[4], (*sparse)[8]}));
    ASSERT_EQ(next_step->size(), 3u);
    EXPECT_EQ((*next_step)[1], (*sparse)[4]);
    EXPECT_EQ((*next_step)[2], (*sparse)[9]);
    EXPECT_NEAR(reported, reference, 1e-6 * reference);
}

TEST(Backend, StepEvaluatesEnergyOfFinalStateOnReportStep)
{
    // No thermo, no barostat: no step but the last evaluates the energy.
    auto frame = make_lattice();
    cuda::md::MD sim;
    sim.set_neighbor(cuda::NeighborList{kCutoff});
    sim.set_evaluator(cuda::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_integrator(cuda::md::VelocityVerlet{1.0});
    sim.build();
    sim.run(frame, 7);
    const double reported = frame.meta.get(kEnergy);

    auto probe = frame;
    cuda::Evaluate eval;
    eval.set_neighbor(cuda::NeighborList{kCutoff});
    eval.set_evaluator(cuda::PairLJCut{kEps, kSigma, kCutoff});
    eval.build();
    eval.run(probe);
    const double fresh = probe.meta.get(kEnergy);
    ASSERT_TRUE(std::isfinite(reported));
    EXPECT_NEAR(reported, fresh, 1e-10 * std::abs(fresh));
}
#endif

// ── execute_phases / prepare_run ────────────────────────────────────────────

TEST(Backend, ExecutePhasesCombinesSlotAndInheritedRequests)
{
    RequestProbe probe;
    Plan<cuda::Component> plan;
    plan.slots.push_back({0, {{&probe}}});
    plan.slots[0].forces_requested = false;
    plan.slots[0].stress_requested = false;
    cuda::Backend backend;
    backend.load(plan);
    backend.execute_phases(0, 0, 1);
    EXPECT_FALSE(probe.observed.forces_requested);
    EXPECT_FALSE(probe.observed.stress_requested);
    EXPECT_FALSE(probe.observed.initializing_forces);
    EXPECT_FALSE(probe.observed.trial_evaluation);
    plan.slots[0].forces_requested = true;
    plan.slots[0].stress_requested = true;
    backend.context().exec = {nullptr, false, false, true, true};
    backend.execute_phases(1, 0, 1);
    EXPECT_FALSE(probe.observed.forces_requested);
    EXPECT_FALSE(probe.observed.stress_requested);
    EXPECT_TRUE(probe.observed.initializing_forces);
    EXPECT_TRUE(probe.observed.trial_evaluation);
}

TEST(Backend, ExecutePhasesRecordsNestedDriverSites)
{
    BorrowedProbe probe("inner_probe");
    BorrowedNode child;
    child.on(evaluate::Phase::evaluate).add_ref(probe);
    auto slot = backend_traits<cuda::device_tag>::nested_slot(std::unique_ptr<BorrowedNode>{}, &child, 1, false, false);
    Session session;
    session.backend.enable_profiling(ProfileLevel::components);
    Plan<cuda::Component> parent;
    parent.slots.resize(1);
    parent.slots[0].ops = {{slot.get()}};
    session.backend.load(parent);
    session.backend.build_components();
    probe.fail_launch = true;
    EXPECT_THROW(session.backend.execute_phases(0, 0, 1), std::runtime_error);
    probe.fail_launch = false;
    session.backend.execute_phases(1, 0, 1);
    session.backend.sync();
    const Profile& profile = session.backend.profile();
    std::uint64_t nested_calls = 0;
    std::uint64_t inner_calls = 0;
    for (std::size_t i = 0; i < profile.size(); ++i)
    {
        const ProfileKey key = profile.key(static_cast<SiteId>(i));
        if (key.component == "nested_driver")
            nested_calls += profile.stat(static_cast<SiteId>(i)).calls;
        if (key.path() == "evaluate/evaluate/inner_probe")
            inner_calls += profile.stat(static_cast<SiteId>(i)).calls;
    }
    // The failed launch and the successful one: each in the parent's site
    // and, inside it, in the nested node's own site.
    EXPECT_EQ(nested_calls, 2u);
    EXPECT_EQ(inner_calls, 2u);
    EXPECT_EQ(profile.dropped_samples(), 0u);
    session.backend.destroy_components();
}

TEST(Backend, PrepareRunRetriesAfterFailureWithoutLeakingIntent)
{
    RequestProbe probe;
    Plan<cuda::Component> plan;
    plan.kind = PhaseKind::Minimizer;
    plan.slots.push_back({slot_of(minimizer::Phase::force), {{&probe}}});
    plan.slots[0].stress_requested = false;
    cuda::Backend backend;
    backend.load(plan);
    probe.fail = true;
    EXPECT_THROW(backend.prepare_run(), std::runtime_error);
    EXPECT_TRUE(probe.observed.initializing_forces);
    EXPECT_FALSE(probe.observed.stress_requested);
    EXPECT_FALSE(backend.context().exec.initializing_forces);
    probe.fail = false;
    EXPECT_NO_THROW(backend.prepare_run());
    EXPECT_EQ(probe.calls, 2);
    backend.prepare_run();
    EXPECT_EQ(probe.calls, 2);
    backend.execute_phases(0, 0, 1);
    EXPECT_EQ(probe.calls, 3);
    EXPECT_FALSE(probe.observed.initializing_forces);
}

// ── refresh_inputs ──────────────────────────────────────────────────────────

// Every release is attempted; the first failure is thrown and the others are
// logged, not lost.
TEST(Backend, ShutdownThrowsTheFirstFailureAndLogsTheOthers)
{
    cpu::Frame frame(1);
    frame.span(kAtom_mass)[0] = 1;
    FailingRelease a("probe_a");
    FailingRelease b("probe_b");
    Plan<cuda::Component> plan;
    plan.kind = PhaseKind::MD;
    plan.slots.push_back({slot_of(md::Phase::force), {{&a}, {&b}}});
    cuda::Backend backend;
    backend.init();
    backend.load(plan);
    backend.materialize(frame);
    backend.build_components();
    std::string thrown;
    testing::internal::CaptureStdout();
    try
    {
        backend.shutdown();
    }
    catch (const std::runtime_error& e)
    {
        thrown = e.what();
    }
    const std::string log = testing::internal::GetCapturedStdout();
    EXPECT_EQ(a.destroys() + b.destroys(), 2);
    ASSERT_TRUE(thrown == "release of probe_a" || thrown == "release of probe_b") << thrown;
    const std::string other = thrown.back() == 'a' ? "release of probe_b" : "release of probe_a";
    EXPECT_NE(log.find(other), std::string::npos) << log;
    EXPECT_EQ(log.find(thrown), std::string::npos) << log;
    EXPECT_EQ(backend.context().stream, nullptr);
}

TEST(Backend, RefreshInputsReusesStorageAndInvalidatesNumericEdits)
{
    cpu::Frame frame(1);
    frame.span(kAtom_mass)[0] = 1;
    frame.span(kAtom_type)[0] = 1;
    InputProbe probe;
    auto plan = input_plan(probe);
    cuda::Backend backend;
    backend.init();
    backend.load(plan);
    backend.materialize(frame);
    backend.build_components();
    backend.prepare_run();
    backend.retrieve(frame);
    auto* positions = backend.frame().atoms.x;
    auto* stream = backend.context().stream;
    frame.span(kAtom_x)[0] = 0.375;
    frame.span(kAtom_vx)[0] = 0.125;
    backend.refresh_inputs(frame);
    EXPECT_EQ(backend.frame().atoms.x, positions);
    EXPECT_EQ(backend.context().stream, stream);
    EXPECT_EQ(probe.builds, 1);
    EXPECT_EQ(probe.destroys, 0);
    EXPECT_EQ(probe.invalidations, 1);
    EXPECT_TRUE(has_input_change(probe.seen, InputChange::Geometry));
    EXPECT_TRUE(has_input_change(probe.seen, InputChange::Velocity));
    backend.prepare_run();
    EXPECT_EQ(probe.launches, 2);
    backend.retrieve(frame);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 0.375);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_vx)[0], 0.125);
    backend.refresh_inputs(frame);
    EXPECT_EQ(probe.invalidations, 1);
    // Outputs do not invalidate a resident input checkpoint.
    frame.span(kAtom_fx)[0] = 7;
    backend.refresh_inputs(frame);
    EXPECT_EQ(probe.invalidations, 1);
    backend.shutdown();
    EXPECT_EQ(probe.destroys, 1);
}

TEST(Backend, RefreshInputsRejectsIdentityChangeBeforeMutation)
{
    cpu::Frame frame(1);
    frame.span(kAtom_type)[0] = 1;
    InputProbe probe;
    auto plan = input_plan(probe);
    cuda::Backend backend;
    backend.init();
    backend.load(plan);
    backend.materialize(frame);
    backend.build_components();
    backend.retrieve(frame);
    frame.span(kAtom_type)[0] = 8;
    EXPECT_THROW(backend.refresh_inputs(frame), std::invalid_argument);
    EXPECT_EQ(probe.invalidations, 0);
    int type = 0;
    ASSERT_EQ(cudaMemcpy(&type, backend.frame().atoms.type, sizeof(type), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(type, 1);
    EXPECT_EQ(frame.span(kAtom_type)[0], 8);
    frame.span(kAtom_type)[0] = 1;
    EXPECT_NO_THROW(backend.refresh_inputs(frame));
    backend.shutdown();
}

TEST(Backend, RefreshInputsKeepsComponentsSupportingPopulationChange)
{
    cpu::Frame frame(1);
    frame.span(kAtom_type)[0] = 1;
    InputProbe probe;
    probe.identity = true;
    auto plan = input_plan(probe);
    cuda::Backend backend;
    backend.init();
    backend.load(plan);
    backend.materialize(frame);
    backend.build_components();
    backend.retrieve(frame);
    auto* stream = backend.context().stream;
    frame = cpu::Frame(2);
    frame.span(kAtom_type)[0] = 6;
    frame.span(kAtom_type)[1] = 8;
    backend.refresh_inputs(frame);
    EXPECT_EQ(backend.frame().n_atoms(), 2);
    EXPECT_EQ(backend.context().stream, stream);
    EXPECT_EQ(probe.builds, 1);
    EXPECT_EQ(probe.destroys, 0);
    EXPECT_TRUE(has_input_change(probe.seen, InputChange::Identity));
    backend.retrieve(frame);
    backend.shutdown();
    EXPECT_EQ(probe.destroys, 1);
}

TEST(Backend, RefreshInputsRestoresCheckpointAfterFailedRefresh)
{
    cpu::Frame frame(1);
    frame.span(kAtom_x)[0] = 0.25;
    InputProbe probe;
    auto plan = input_plan(probe);
    cuda::Backend backend;
    backend.init();
    backend.load(plan);
    backend.materialize(frame);
    backend.build_components();
    backend.retrieve(frame);
    frame.span(kAtom_x)[0] = 1.5;
    probe.fail = true;
    EXPECT_THROW(backend.refresh_inputs(frame), std::runtime_error);
    // The user corrects input to the exact previous checkpoint. A pure
    // snapshot comparison would miss the partially refreshed device state.
    frame.span(kAtom_x)[0] = 0.25;
    cuda::ForceFault fault{};
    fault.kinds = cuda::ForceFault::kConversion;
    ASSERT_EQ(cudaMemcpy(backend.frame().force_fault, &fault, sizeof(fault), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_NO_THROW(backend.refresh_inputs(frame));
    backend.retrieve(frame);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 0.25);
    EXPECT_EQ(probe.invalidations, 2);
    backend.shutdown();
}
