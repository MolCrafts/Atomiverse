/// @file tests/cpu/driver/test_driver.cpp
/// @brief Unit tests of the CPU loop node `cpu::Driver<PhaseEnum>`
///        (cpu/driver/driver.h): `build()` (default installation, role
///        validation through `require_*`, the per-phase force request, the
///        physical contract, the long-range pairing and the timestep
///        negotiation), `requires_tag_index`, the categorical
///        setters and their ownership / workflow-kind rules, criterion
///        registration and the per-iteration verdict composition of
///        `poll_criteria_`, the failure unwinding of a run, the live mount
///        table (`begin_run_`, `unfix`, `shutdown`), and nesting (`build_on`,
///        `run_nested`).
///
/// Presets (`MD`, `Minimize`, `Evaluate`, `MC`, `PathDriver`) and bare
/// `Driver<>` subclasses are the vehicles; every assertion pins code of
/// `cpu::Driver`. What a preset installs or validates itself is tested with
/// that preset.
///
/// Status is per loop: a nested loop's verdict lands on its own
/// `IterationStatus` and cannot stop its parent (the bug shipped twice: LBFGS
/// once wrote the outer `converged` unconditionally, and the first converged
/// NEB image would have stopped the whole band).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/iteration_status.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/constraint_protocol.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/long_range_protocol.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#ifdef ATV_HAS_MINIMIZER
#include "atomiverse/cpu/minimize/minimize.h"
#endif
#ifdef ATV_HAS_PATH
#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/path/path_driver.h"
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
#include "atomiverse/cpu/semiempirical/am1.h"
#endif
#ifdef ATV_HAS_NEIGHBOR
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#endif
#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/dynamics/configurational_temperature.h"
#include "atomiverse/cpu/potentials/pair_born.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#endif

#include "cpu/driver/driver_test_helpers.h"
#ifdef ATV_HAS_POTENTIALS
#include "cpu/dynamics/nacl_fixture.h"
#endif

using namespace ATV;

using atv_test::make_trivial_frame;
using atv_test::StubBareInfra;
using atv_test::StubEnergyEvaluator;
using atv_test::StubForceEvaluator;
using atv_test::StubIntegrator;
using atv_test::StubOptimizer;
using atv_test::StubProbeEnergy;
using atv_test::StubProbeForce;

namespace
{

bool message_mentions(const std::exception& e, const std::string& needle)
{
    return std::string(e.what()).find(needle) != std::string::npos;
}

/// `d.build()` must throw a `std::runtime_error` whose message names `needle`.
template <typename D>
void expect_build_error(D& d, const std::string& needle)
{
    try
    {
        d.build();
        ADD_FAILURE() << "expected build() to throw, mentioning '" << needle << "'";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_TRUE(message_mentions(e, needle)) << e.what();
    }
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

template <typename PhaseEnum>
void fill_slots(Plan<cpu::Component>& plan)
{
    plan.slots.resize(static_cast<std::size_t>(slot_count<PhaseEnum>()));
    for (int p = 0; p < slot_count<PhaseEnum>(); ++p)
        plan.slots[static_cast<std::size_t>(p)].phase = p;
}

// ── Lifecycle probes ────────────────────────────────────────────────────────

struct ProbeState
{
    int builds = 0;
    int launches = 0;
    int destroys = 0;
};

/// Potential bound at `evaluate`, whose destructor reports into a shared
/// state so a test can see who destroyed it and when.
class LifetimeProbe final : public cpu::Potential
{
  public:
    explicit LifetimeProbe(std::shared_ptr<ProbeState> state) : state_(std::move(state)) {}

    LifetimeProbe(const LifetimeProbe&) = delete;
    LifetimeProbe& operator=(const LifetimeProbe&) = delete;
    LifetimeProbe(LifetimeProbe&& other) noexcept : state_(std::move(other.state_)) {}
    LifetimeProbe& operator=(LifetimeProbe&&) = delete;

    ~LifetimeProbe() override
    {
        if (state_)
            ++state_->destroys;
    }

    [[nodiscard]] std::string name() const override { return "lifetime_probe"; }
    [[nodiscard]] Role role() const override { return 0; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {make_binding(evaluate::Phase::evaluate, 0)};
    }
    void build(const cpu::BuildContext& /*ctx*/) override { ++state_->builds; }
    void launch(const cpu::LaunchContext& /*ctx*/) override { ++state_->launches; }

  private:
    std::shared_ptr<ProbeState> state_;
};

class FailingLifecycleProbe : public cpu::Potential
{
  public:
    [[nodiscard]] std::string name() const override { return "failing_lifecycle_probe"; }
    void build(const cpu::BuildContext& /*ctx*/) override
    {
        if (fail_build)
            throw std::runtime_error("build failure");
        ++builds;
    }
    void launch(const cpu::LaunchContext& /*ctx*/) override
    {
        if (fail_launch)
            throw std::runtime_error("launch failure");
    }
    void destroy(const cpu::DestroyContext& ctx) override
    {
        ++destroys;
        observed_rows = ctx.frame.nlocal();
    }
    bool fail_build = false, fail_launch = true;
    int builds = 0, destroys = 0;
    std::size_t observed_rows = 0;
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
    std::function<void()> action;
    int builds = 0, launches = 0, destroys = 0;

    std::string label_;
};

class CountedObs : public cpu::Observer
{
  public:
    [[nodiscard]] std::string name() const override { return "counted_obs"; }
    void build(const cpu::BuildContext& /*ctx*/) override { ++builds; }
    void destroy(const cpu::DestroyContext& /*ctx*/) override { ++destroys; }
    void launch(const cpu::LaunchContext& /*ctx*/) override { ++launches; }
    int builds = 0;
    int destroys = 0;
    int launches = 0;
};

/// Unmounts `counted_obs` from inside its own launch.
class LaunchUnfixer : public cpu::Observer
{
  public:
    cpu::md::MD* host = nullptr;
    [[nodiscard]] std::string name() const override { return "launch_unfixer"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override
    {
        if (host)
            host->unfix("counted_obs");
    }
};

/// Records `LaunchContext::forces_requested` on every launch. A plain
/// Component, so it never doubles as a preset's energy source.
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
    int launches = 0;
    int true_launches = 0;
    int false_launches = 0;

    std::string tag_;
};

/// Records which Runtime, decomposition and frame its build / launch saw.
class RuntimeProbe : public cpu::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "runtime_probe"; }
    void build(const cpu::BuildContext& ctx) override
    {
        ++builds;
        build_runtime = ctx.runtime.exec.runtime;
    }
    void launch(const cpu::LaunchContext& ctx) override
    {
        ++calls;
        launch_runtime = ctx.runtime.exec.runtime;
        launch_dd = ctx.runtime.md.dd;
        frame_addr = &ctx.frame;
    }
    int builds = 0;
    int calls = 0;
    cpu::Runtime* build_runtime = nullptr;
    cpu::Runtime* launch_runtime = nullptr;
    const void* launch_dd = nullptr;
    const void* frame_addr = nullptr;
};

/// Counts build/launch/destroy; publishes zero force after `at` calls.
class ConvergeAt : public cpu::Component
{
  public:
    explicit ConvergeAt(int at) : at_(at) {}
    [[nodiscard]] std::string name() const override { return "converge_at"; }
    void build(const cpu::BuildContext& /*ctx*/) override { ++builds; }
    void destroy(const cpu::DestroyContext& /*ctx*/) override { ++destroys; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        const bool done = (calls >= at_);
        ++calls;
        if (auto* m = ctx.runtime.loop.metrics)
        {
            m->max_force = done ? 0.0 : 1e3;
            m->rms_force = done ? 0.0 : 1e3;
            m->energy_change = done ? 0.0 : 1e3;
            m->has_displacement = false;
        }
    }
    int builds = 0;
    int destroys = 0;
    int calls = 0;

    int at_;
};

/// Publishes a fixed force into the active loop's metrics.
class PublishForce : public cpu::Component
{
  public:
    explicit PublishForce(double f) : f_(f) {}
    [[nodiscard]] std::string name() const override { return "publish_force"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        if (auto* m = ctx.runtime.loop.metrics)
        {
            m->max_force = f_;
            m->rms_force = f_;
            m->energy_change = f_;
            m->has_displacement = false;
        }
    }

  private:
    double f_;
};

/// Counts its launches and runs an optional action.
class ActionHook : public cpu::Component
{
  public:
    std::function<void(const cpu::LaunchContext&)> action;
    [[nodiscard]] std::string name() const override { return "hook"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        if (action)
            action(ctx);
    }
};

/// A Verlet neighbor provider whose supported cutoff is min(2.5, reach) [Å]:
/// its enumeration reach includes the skin, its interaction cutoff does not.
class SpyNeighbor : public cpu::Component, public cpu::NeighborProvider
{
  public:
    int n_decide = 0;
    int delay = 10;
    double reach = 0;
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
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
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

/// Evaluate-kind default bindings, for the kind gate of an MD driver.
class EvaluateKindProbe : public cpu::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "evaluate_kind_probe"; }
    [[nodiscard]] Role role() const override { return 0; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {make_binding(evaluate::Phase::evaluate, 0)};
    }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
};

// ── Criteria ────────────────────────────────────────────────────────────────

/// A stop-only guard written outside the library (LAMMPS `fix halt`): it
/// reads the frame (kinetic energy) and the context (DOF count).
class StopWhenTooHot : public cpu::Criterion
{
  public:
    explicit StopWhenTooHot(double t_max) : t_max_(t_max) {}
    [[nodiscard]] std::string name() const override { return "stop_when_too_hot"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {} // verdict-only
    Verdict verdict(const cpu::LoopState& s) override
    {
        const int ndof = s.runtime.md.n_dof_global;
        if (ndof <= 0)
            return Verdict::Continue;
        const double T = 2.0 * s.frame.meta.get(kKinetic) / (ndof * units::UnitSystem::lj().boltzmann_constant());
        return (T > t_max_) ? Verdict::Stop : Verdict::Continue;
    }

    double t_max_;
};

/// Returns Converged without declaring itself a convergence requirement.
class UndeclaredSuccess : public cpu::Criterion
{
  public:
    [[nodiscard]] std::string name() const override { return "undeclared_success"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
    Verdict verdict(const cpu::LoopState& /*state*/) override { return Verdict::Converged; }
};

/// A no-op `scf::Phase::fock` stage that counts its launches.
class StageProbe : public cpu::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "scf_stage_probe"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override { ++launches; }
    int launches = 0;
};

/// Always votes Continue; records how many stages had run at its first poll.
class ContinueCriterion : public cpu::Criterion
{
  public:
    explicit ContinueCriterion(const StageProbe* stage) : stage_(stage) {}
    [[nodiscard]] std::string name() const override { return "continue_criterion"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
    Verdict verdict(const cpu::LoopState& /*state*/) override
    {
        if (polls == 0 && stage_)
            stage_at_first_poll = stage_->launches;
        ++polls;
        return Verdict::Continue;
    }
    int polls = 0;
    int stage_at_first_poll = -1;

    const StageProbe* stage_;
};

/// Continue for the first `at` polls, then Converged. It only RETURNS a
/// verdict; it cannot write the loop's status.
class ConvergeAfter : public cpu::Criterion
{
  public:
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    explicit ConvergeAfter(int at) : at_(at) {}
    [[nodiscard]] std::string name() const override { return "converge_after"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
    Verdict verdict(const cpu::LoopState& /*state*/) override
    {
        const bool done = polls >= at_;
        ++polls;
        return done ? Verdict::Converged : Verdict::Continue;
    }
    int polls = 0;

    int at_;
};

class AlwaysConverged : public cpu::Criterion
{
  public:
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    [[nodiscard]] std::string name() const override { return "always_converged"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
    Verdict verdict(const cpu::LoopState& /*state*/) override
    {
        ++polls;
        return Verdict::Converged;
    }
    int polls = 0;
};

class AlwaysStop : public cpu::Criterion
{
  public:
    [[nodiscard]] std::string name() const override { return "always_stop"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
    Verdict verdict(const cpu::LoopState& /*state*/) override
    {
        ++polls;
        return Verdict::Stop;
    }
    int polls = 0;
};

// ── Loop nodes ──────────────────────────────────────────────────────────────

/// Exposes the poll and the outer status / metrics of an MD-phase loop.
class PollDriver : public cpu::Driver<md::Phase>
{
  public:
    void validate_components() const override {}
    using cpu::Driver<md::Phase>::poll_criteria_;
    using cpu::Driver<md::Phase>::metrics;
    using cpu::Driver<md::Phase>::mutable_outer_status;
};

/// A loop over `scf::Phase` whose `run()` composes the protected loop
/// primitives: `budget` iterations, polling after the stages of each.
struct ScfPhaseProbe : cpu::Driver<scf::Phase>
{
    // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method): the entry point of this loop; the base one is protected
    int run(cpu::Frame& frame, int budget)
    {
        setup_pass(frame);
        int iters = 0;
        for (int s = 0; s < budget; ++s)
        {
            mutable_outer_status().reset();
            step_once(s);
            ++iters;
            if (poll_criteria_(s) != Verdict::Continue)
                break;
        }
        teardown_pass();
        return iters;
    }

  protected:
    void validate_components() const override {}
};

/// Minimal loop over md::Phase — a PARENT with the same primitive `run()`.
class OuterLoop : public cpu::Driver<md::Phase>
{
  public:
    // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method): the entry point of this loop; the base one is protected
    int run(cpu::Frame& frame, int budget)
    {
        setup_pass(frame);
        int iters = 0;
        for (int s = 0; s < budget; ++s)
        {
            mutable_outer_status().reset();
            step_once(s);
            ++iters;
            if (poll_criteria_(s) != Verdict::Continue)
                break;
        }
        teardown_pass();
        return iters;
    }

  protected:
    void validate_components() const override {}
};

/// Minimal loop over minimizer::Phase — a CHILD with a different enum.
class InnerLoop : public cpu::Driver<minimizer::Phase>
{
  public:
    int default_budget() const override { return 10; }

  protected:
    void validate_components() const override {}
};

/// A loop over `scf::Phase` that sets up, steps once and tears down.
class DirectScfLoop : public cpu::Driver<scf::Phase>
{
  public:
    void run(cpu::Frame& frame)
    {
        setup_pass(frame);
        step_once(0);
        teardown_pass();
    }

  protected:
    void validate_components() const override {}
};

/// A sampling loop whose live run is opened by hand.
class LiveLoop : public cpu::Driver<sampling::Phase>
{
  public:
    void validate_components() const override {}
    using Driver::begin_run_;
    using Driver::flush_live_;
    cpu::Runtime& runtime() { return *this->backend_; }
};

/// An MD-phase loop whose `run()` only opens (or refreshes) the live run.
class ContractDriver : public cpu::Driver<md::Phase>
{
  public:
    ContractDriver() = default;
    ContractDriver(const ContractDriver&) = delete;
    ContractDriver& operator=(const ContractDriver&) = delete;
    ContractDriver(ContractDriver&&) = delete;
    ContractDriver& operator=(ContractDriver&&) = delete;
    ~ContractDriver() override { this->flush_live_(); }
    // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method): the entry point of this loop; the base one is protected
    void run(cpu::Frame& frame, int /*unused*/) { this->begin_run_(frame); }

  protected:
    void validate_components() const override {}
};

/// Counts `install_defaults()` and injects the integrator from inside it —
/// chaining to `MD::install_defaults()` so MD's own infrastructure stays.
class HookCounterDynamics : public cpu::md::MD
{
  public:
    int install_calls = 0;
    StubIntegrator integ;

  protected:
    void install_defaults() override
    {
        ++install_calls;
        cpu::md::MD::install_defaults();
        this->on(md::Phase::initial_integrate).add_ref(integ);
    }
};

/// A long-range half that opts into the typed protocol — proves the Driver
/// keys on `as_long_range_participant()`, not on concrete CoulLong / Ewald
/// classes or component names.
class LongRangeStub final : public cpu::Potential, public cpu::LongRangeParticipant
{
  public:
    LongRangeStub(std::string name, cpu::LongRangeRole role, double alpha, bool provides_stress = false)
        : name_(std::move(name)), contract_{role, alpha, 0, 0}, provides_stress_(provides_stress)
    {
    }

    [[nodiscard]] std::string name() const override { return name_; }
    [[nodiscard]] Role role() const override { return 0; }
    [[nodiscard]] bool provides_system_stress() const override { return provides_stress_; }
    [[nodiscard]] const cpu::LongRangeParticipant* as_long_range_participant() const override { return this; }
    [[nodiscard]] cpu::LongRangeContract long_range_contract() const override { return contract_; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {make_binding(md::Phase::force)};
    }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}

  private:
    std::string name_;
    cpu::LongRangeContract contract_;
    bool provides_stress_ = false;
};

class StressConsumerStub final : public cpu::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "stress-consumer"; }
    [[nodiscard]] bool requires_system_stress() const override { return true; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {make_binding(md::Phase::final_integrate)};
    }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
};

/// The message of the `build()` error, or "" (and a failure) if none.
std::string build_error(cpu::md::MD& sim)
{
    try
    {
        sim.build();
    }
    catch (const std::runtime_error& err)
    {
        return err.what();
    }
    ADD_FAILURE() << "expected MD::build() to reject the component graph";
    return {};
}

// ── Timestep protocol stubs ─────────────────────────────────────────────────

constexpr double kDt = 0.5;      // [fs] — the nuclear timestep under test
constexpr double kOtherDt = 1.0; // [fs] — a DIFFERENT, conflicting one

/// @brief Test-only integrator that publishes a timestep [fs] through the
/// protocol. Deliberately not one of the shipping integrators: the push walk
/// must key on the typed accessor, never on a concrete class or a name.
class TimestepProviderStub final : public ATV::cpu::Integrator, public ATV::cpu::TimestepProvider
{
  public:
    TimestepProviderStub(std::string name, double dt_fs) : name_(std::move(name)), dt_fs_(dt_fs) {}

    [[nodiscard]] std::string name() const override { return name_; }
    [[nodiscard]] const ATV::cpu::TimestepProvider* as_timestep_provider() const override { return this; }
    [[nodiscard]] double timestep() const override { return dt_fs_; }
    [[nodiscard]] std::vector<ATV::DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0)};
    }
    void launch(const ATV::cpu::LaunchContext& /*ctx*/) override {}

  private:
    std::string name_;
    double dt_fs_;
};

/// @brief Test-only consumer: records the pushed dt [fs] and whether it had
/// already arrived by the time its own component `build()` ran.
///
/// `set_timestep` reproduces the documented contract of the real consumers
/// (`GPWEvaluator`, later `MeanFieldMethod`): a dt that is not finite and > 0
/// is rejected where it arrives, so a bad value can never be stored.
class TimestepConsumerStub final : public ATV::cpu::Component, public ATV::cpu::TimestepConsumer
{
  public:
    TimestepConsumerStub(std::string name, bool required) : name_(std::move(name)), required_(required) {}

    int set_calls = 0;
    int build_calls = 0;
    double received_dt_fs = 0.0;
    bool dt_known_at_build = false;

    [[nodiscard]] std::string name() const override { return name_; }
    ATV::cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    [[nodiscard]] bool timestep_required() const override { return required_; }

    void set_timestep(double dt_fs) override
    {
        if (!(dt_fs > 0.0) || !std::isfinite(dt_fs))
            throw std::invalid_argument(name_ + ": timestep must be finite and > 0 [fs], got " + std::to_string(dt_fs));
        ++set_calls;
        received_dt_fs = dt_fs;
    }

    /// @brief True once a usable nuclear dt has been received.
    [[nodiscard]] bool holds_usable_dt() const { return received_dt_fs > 0.0 && std::isfinite(received_dt_fs); }

    [[nodiscard]] std::vector<ATV::DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, 0)};
    }
    void build(const ATV::cpu::BuildContext& /*ctx*/) override
    {
        ++build_calls;
        dt_known_at_build = holds_usable_dt();
    }
    void launch(const ATV::cpu::LaunchContext& /*ctx*/) override {}

    std::string name_;
    bool required_;
};

// ── Tag-index declaration ───────────────────────────────────────────────────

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

#ifdef ATV_HAS_POTENTIALS
/// A force term with no curvature: a uniform push that is not declared an
/// external drive.
class UndeclaredPush : public cpu::Potential
{
  public:
    [[nodiscard]] std::string name() const override { return "undeclared_push"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        for (int i = 0; i < ctx.frame.nlocal(); ++i)
            ctx.frame.span(kAtom_fx)[i] += 0.01;
    }
};
#endif

} // namespace

// ════ build() ══════════════════════════════════════════════════════════════

/// `install_defaults()` runs once per build and BEFORE `validate_components()`:
/// the integrator it injects satisfies MD's required role.
TEST(Driver, BuildInstallsDefaultsBeforeValidation)
{
    HookCounterDynamics d;
    StubForceEvaluator force;
    d.on(md::Phase::force).add_ref(force);

    EXPECT_NO_THROW(d.build());
    EXPECT_EQ(d.install_calls, 1);
}

/// `phase_wants_forces` defaults to true: the force / evaluate slots of the
/// presets that do not override it launch requesting forces.
TEST(Driver, BuildRequestsForcesOnEveryPhaseByDefault)
{
    {
        SCOPED_TRACE("MD force");
        cpu::Frame frame = make_trivial_frame(2);
        StubIntegrator integrator;
        StubForceEvaluator force;
        ForcesFlagProbe probe{"probe_md_force"};
        cpu::md::MD sim;
        sim.on(md::Phase::initial_integrate).add_ref(integrator);
        sim.on(md::Phase::force).add_ref(force, /*order=*/0);
        sim.on(md::Phase::force).add_ref(probe, /*order=*/10);
        sim.build();
        sim.run(frame, /*n_steps=*/1);
        ASSERT_GT(probe.launches, 0);
        EXPECT_EQ(probe.false_launches, 0) << "MD's force phase was launched energy-only";
        EXPECT_EQ(probe.true_launches, probe.launches);
    }
#ifdef ATV_HAS_MINIMIZER
    {
        SCOPED_TRACE("Minimize force");
        cpu::Frame frame = make_trivial_frame(2);
        StubOptimizer optimizer;
        StubEnergyEvaluator energy;
        ForcesFlagProbe probe{"probe_min_force"};
        cpu::minimizer::Minimize opt;
        opt.on(minimizer::Phase::search_direction).add_ref(optimizer);
        opt.on(minimizer::Phase::force).add_ref(energy, /*order=*/0);
        opt.on(minimizer::Phase::force).add_ref(probe, /*order=*/10);
        opt.add_criterion(cpu::ForceConverged{});
        opt.build();
        opt.run(frame, /*max_iter=*/1);
        ASSERT_GT(probe.launches, 0);
        EXPECT_EQ(probe.false_launches, 0) << "Minimize's force phase was launched energy-only";
        EXPECT_EQ(probe.true_launches, probe.launches);
    }
#endif
    {
        SCOPED_TRACE("Evaluate evaluate");
        cpu::Frame frame = make_trivial_frame(2);
        StubEnergyEvaluator energy;
        ForcesFlagProbe probe{"probe_evaluate"};
        cpu::Evaluate e;
        e.on(evaluate::Phase::evaluate).add_ref(energy, /*order=*/0);
        e.on(evaluate::Phase::evaluate).add_ref(probe, /*order=*/10);
        e.build();
        e.run(frame);
        ASSERT_GT(probe.launches, 0);
        EXPECT_EQ(probe.false_launches, 0) << "Evaluate's evaluate phase was launched energy-only";
        EXPECT_EQ(probe.true_launches, probe.launches);
    }
}

TEST(Driver, BuildRetainsMountsAndRecompilesSamePlan)
{
    class LiveProbe : public cpu::Potential
    {
      public:
        [[nodiscard]] std::string name() const override { return "live_probe"; }
        void launch(const cpu::LaunchContext& /*ctx*/) override {}
    };
    cpu::Evaluate eval;
    LiveProbe a;
    LiveProbe b;
    eval.on(evaluate::Phase::evaluate).add_ref(a);
    eval.on(evaluate::Phase::evaluate).add_ref(b);
    eval.build();
    // 2 user probes + 4 preset-mounted infrastructure components. The halo
    // adapters stopped being auto-mounted when Comm moved onto the Runtime
    // (lammps-comm-brick-05), dropping the count from 7.
    EXPECT_EQ(eval.mounted().size(), 6u);
    EXPECT_TRUE(eval.is_mounted(PluginIdentity{&a}));
    EXPECT_TRUE(eval.is_mounted(PluginIdentity{&b}));
    EXPECT_FALSE((PluginIdentity{&a} == PluginIdentity{&b}));

    const auto first = eval.plan();
    eval.build();
    const auto& second = eval.plan();
    ASSERT_EQ(first.slots.size(), second.slots.size());
    for (std::size_t s = 0; s < first.slots.size(); ++s)
    {
        ASSERT_EQ(first.slots[s].ops.size(), second.slots[s].ops.size());
        for (std::size_t o = 0; o < first.slots[s].ops.size(); ++o)
            EXPECT_EQ(first.slots[s].ops[o].component, second.slots[s].ops[o].component);
    }
}

/// The neighbor list must cover each consumer's interaction cutoff — its
/// supported cutoff, which excludes the skin — at build and again when a
/// consumer is mounted on a live run.
TEST(Driver, BuildRejectsInteractionCutoffBeyondNeighborCoverage)
{
    SpyNeighbor neighbor;
    neighbor.reach = 2.8;
    CutoffConsumer consumer;
    CutoffConsumer added;
    auto frame = one_atom();
    ContractDriver driver;
    driver.on(md::Phase::neighbor).add_ref(neighbor);
    driver.on(md::Phase::force).add_ref(consumer);
    EXPECT_THROW(driver.build(), std::runtime_error);
    consumer.cutoff = 2.5;
    ASSERT_NO_THROW(driver.build());
    ASSERT_NO_THROW(driver.run(frame, 0));
    driver.on(md::Phase::force).add_ref(added);
    EXPECT_THROW(driver.run(frame, 0), std::runtime_error);
}

/// A real-space long-range half needs exactly one reciprocal-space partner,
/// and vice versa (`validate_long_range_contract_`).
TEST(Driver, BuildRejectsUnpairedLongRangeHalf)
{
    struct Case
    {
        const char* name;
        cpu::LongRangeRole role;
        const char* missing;
    };
    for (const Case c :
         {Case{"real-half", cpu::LongRangeRole::RealSpace, "exactly one reciprocal-space partner"},
          Case{"reciprocal-half", cpu::LongRangeRole::ReciprocalSpace, "exactly one real-space partner"}})
    {
        SCOPED_TRACE(c.name);
        cpu::md::MD sim;
        sim.set_integrator(cpu::md::VelocityVerlet{1.0});
        sim.set_evaluator(LongRangeStub{c.name, c.role, 0.3});
        const std::string error = build_error(sim);
        EXPECT_NE(error.find(c.name), std::string::npos);
        EXPECT_NE(error.find(c.missing), std::string::npos);
    }
}

/// Two halves of one role are rejected, naming both by `name()`.
TEST(Driver, BuildRejectsDuplicateLongRangeRole)
{
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{1.0});
    sim.set_evaluator(LongRangeStub{"real-a", cpu::LongRangeRole::RealSpace, 0.3});
    sim.set_evaluator(LongRangeStub{"real-b", cpu::LongRangeRole::RealSpace, 0.3});
    sim.set_evaluator(LongRangeStub{"reciprocal", cpu::LongRangeRole::ReciprocalSpace, 0.3});
    const std::string error = build_error(sim);
    EXPECT_NE(error.find("duplicate real-space"), std::string::npos);
    EXPECT_NE(error.find("real-a"), std::string::npos);
    EXPECT_NE(error.find("real-b"), std::string::npos);
}

/// The two halves must split the interaction at the same Ewald alpha.
TEST(Driver, BuildRejectsLongRangeAlphaMismatch)
{
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{1.0});
    sim.set_evaluator(LongRangeStub{"real", cpu::LongRangeRole::RealSpace, 0.3});
    sim.set_evaluator(LongRangeStub{"reciprocal", cpu::LongRangeRole::ReciprocalSpace, 0.31});
    const std::string error = build_error(sim);
    EXPECT_NE(error.find("alpha mismatch"), std::string::npos);
    EXPECT_NE(error.find("real"), std::string::npos);
    EXPECT_NE(error.find("reciprocal"), std::string::npos);
}

/// A matched pair builds as ordinary components, also next to a stress
/// consumer: the halves only need to agree on alpha.
TEST(Driver, BuildAcceptsMatchedLongRangePair)
{
    {
        cpu::md::MD sim;
        sim.set_integrator(cpu::md::VelocityVerlet{1.0});
        sim.set_evaluator(LongRangeStub{"real", cpu::LongRangeRole::RealSpace, 0.3});
        sim.set_evaluator(LongRangeStub{"reciprocal", cpu::LongRangeRole::ReciprocalSpace, 0.3});
        EXPECT_NO_THROW(sim.build());
    }
    {
        cpu::md::MD sim;
        sim.set_integrator(cpu::md::VelocityVerlet{1.0});
        sim.set_evaluator(LongRangeStub{"real", cpu::LongRangeRole::RealSpace, 0.3});
        sim.set_evaluator(LongRangeStub{"reciprocal", cpu::LongRangeRole::ReciprocalSpace, 0.3,
                                        /*provides_stress=*/false});
        sim.set_observer(StressConsumerStub{});
        EXPECT_NO_THROW(sim.build());
    }
}

/// One participant bound at two phases is one half, not a duplicate.
TEST(Driver, BuildCountsMultiPhaseLongRangeParticipantOnce)
{
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{1.0});
    sim.set_evaluator(LongRangeStub{"real", cpu::LongRangeRole::RealSpace, 0.3});
    LongRangeStub reciprocal{"reciprocal", cpu::LongRangeRole::ReciprocalSpace, 0.3};
    sim.on(md::Phase::force).add_ref(reciprocal);
    sim.on(md::Phase::end_of_step).add_ref(reciprocal);
    EXPECT_NO_THROW(sim.build());
}

#ifdef ATV_HAS_POTENTIALS
/// With a curvature consumer mounted, a force term that is neither a
/// `CurvatureSource` nor an `ExternalDrive` is refused at build
/// (`negotiate_curvature_`). The throw is the driver's, not the observer's.
TEST(Driver, BuildRejectsForceTermWithoutCurvatureSource)
{
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_evaluator(cpu::PairBorn{nacl_fixture::tosi_fumi(), nacl_fixture::kCut});
    eval.on(evaluate::Phase::evaluate).add(UndeclaredPush{}, 5);
    cpu::ConfigurationalTemperature observer;
    eval.on(evaluate::Phase::finalize).add_ref(observer);
    EXPECT_THROW(eval.build(), std::runtime_error);
}
#endif

// ════ build() / run(): timestep negotiation (negotiate_timestep_) ═════════
// The driver pushes the one integrator's dt to every TimestepConsumer and owns
// the conflict / missing / invalid checks. MD is the vehicle.

/// Two integrators publishing different dt is a broken setup — one of them is
/// wrong and the engine cannot know which. The throw must name BOTH, because
/// naming one leaves the user diffing the whole component set for the other.
/// Unconditional: no consumer is registered here, so this is not "the push
/// failed", it is "the clock is ambiguous".
TEST(Driver, BuildRejectsConflictingTimestepProvidersNamingBoth)
{
    TimestepProviderStub fast{"stub_integrator_dt_half", kDt};
    TimestepProviderStub slow{"stub_integrator_dt_one", kOtherDt};
    atv_test::NoOpForce force;
    cpu::md::MD sim; // declared last: the driver destructs first

    sim.on(md::Phase::initial_integrate).add_ref(fast, 0);
    sim.on(md::Phase::initial_integrate).add_ref(slow, 10);
    sim.set_observer_ref(force);

    try
    {
        sim.build();
        FAIL() << "expected MD::build() to reject two disagreeing timesteps";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_TRUE(message_mentions(e, "stub_integrator_dt_half")) << e.what();
        EXPECT_TRUE(message_mentions(e, "stub_integrator_dt_one")) << e.what();
    }
}

/// Equal timestep values do not make two independent integrators one owner.
TEST(Driver, BuildRejectsTwoTimestepProvidersWithEqualTimesteps)
{
    TimestepProviderStub one{"stub_integrator_a", kDt};
    TimestepProviderStub two{"stub_integrator_b", kDt};
    atv_test::NoOpForce force;
    TimestepConsumerStub consumer{"stub_dt_consumer", /*required=*/true};
    cpu::md::MD sim;

    sim.on(md::Phase::initial_integrate).add_ref(one, 0);
    sim.on(md::Phase::initial_integrate).add_ref(two, 10);
    sim.set_observer_ref(force);
    sim.set_observer_ref(consumer);

    EXPECT_THROW(sim.build(), std::runtime_error);
    EXPECT_EQ(consumer.set_calls, 0);
}

/// One provider bound at both integration phases is one clock, not two.
TEST(Driver, BuildAcceptsOneProviderBoundToBothIntegrationPhases)
{
    TimestepProviderStub clock{"clock", kDt};
    TimestepConsumerStub consumer{"consumer", true};
    atv_test::NoOpForce force;
    cpu::md::MD sim;
    sim.on(md::Phase::initial_integrate).add_ref(clock);
    sim.on(md::Phase::final_integrate).add_ref(clock);
    sim.set_observer_ref(force);
    sim.set_observer_ref(consumer);
    EXPECT_NO_THROW(sim.build());
    EXPECT_EQ(consumer.set_calls, 1);
}

/// A consumer that cannot run without a dt (`cpmd == true`) and no provider is
/// the exact silent-wrong-answer this protocol exists to kill. The message must
/// name the consumer AND the protocol, so the fix ("add an MD integrator") is
/// readable from the error alone.
TEST(Driver, BuildRejectsRequiredTimestepConsumerWithoutProvider)
{
    StubIntegrator integrator; // an Integrator, but NO provider
    atv_test::NoOpForce force;
    TimestepConsumerStub consumer{"stub_dt_consumer", /*required=*/true};
    cpu::md::MD sim;

    sim.on(md::Phase::initial_integrate).add_ref(integrator);
    sim.set_observer_ref(force);
    sim.set_observer_ref(consumer);

    try
    {
        sim.build();
        FAIL() << "expected MD::build() to reject a required timestep consumer "
                  "with no TimestepProvider";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_TRUE(message_mentions(e, "stub_dt_consumer")) << e.what();
        EXPECT_TRUE(message_mentions(e, "TimestepProvider")) << e.what();
    }
    EXPECT_EQ(consumer.set_calls, 0);
}

/// Opt-in means opt-in: a consumer that declares it can run without a dt is
/// not a reason to demand an integrator protocol, and it is never handed one
/// it did not ask for when no provider exists.
TEST(Driver, BuildAcceptsOptionalTimestepConsumerWithoutProvider)
{
    StubIntegrator integrator; // no provider
    atv_test::NoOpForce force;
    TimestepConsumerStub consumer{"stub_dt_consumer", /*required=*/false};
    cpu::md::MD sim;

    sim.on(md::Phase::initial_integrate).add_ref(integrator);
    sim.set_observer_ref(force);
    sim.set_observer_ref(consumer);

    EXPECT_NO_THROW(sim.build());
    EXPECT_EQ(consumer.set_calls, 0);
    EXPECT_FALSE(consumer.holds_usable_dt());
}

/// A published dt of 0 fs or +inf fs fails the build and never reaches a
/// consumer as a stored value.
TEST(Driver, BuildRejectsNonPositiveOrNonFiniteProviderTimestep)
{
    const std::pair<const char*, double> cases[] = {
        {"stub_integrator_dt_zero", 0.0},
        {"stub_integrator_dt_inf", std::numeric_limits<double>::infinity()},
    };
    for (const auto& [label, dt] : cases)
    {
        SCOPED_TRACE(label);
        TimestepProviderStub provider{label, dt};
        atv_test::NoOpForce force;
        TimestepConsumerStub consumer{"stub_dt_consumer", /*required=*/true};
        cpu::md::MD sim;

        sim.set_observer_ref(provider);
        sim.set_observer_ref(force);
        sim.set_observer_ref(consumer);

        try
        {
            sim.build();
            ADD_FAILURE() << "expected MD::build() to reject a published dt of " << dt << " fs";
        }
        catch (const std::exception& e)
        {
            EXPECT_EQ(consumer.set_calls, 0) << e.what();
            EXPECT_FALSE(consumer.holds_usable_dt()) << e.what();
        }
    }
}

/// The push runs at the END of `install_defaults()`, i.e. inside driver
/// `build()` and strictly before any component `build()` — that ordering is
/// what lets a consumer validate its own dt at build time.
TEST(Driver, BuildPushesTimestepBeforeComponentBuild)
{
    atv_test::NoOpForce force;
    TimestepConsumerStub consumer{"stub_dt_consumer", /*required=*/true};
    cpu::md::MD sim;

    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_observer_ref(force);
    sim.set_observer_ref(consumer);
    sim.build();

    EXPECT_EQ(consumer.set_calls, 1);
    EXPECT_DOUBLE_EQ(consumer.received_dt_fs, kDt);
    EXPECT_EQ(consumer.build_calls, 0) << "driver build() must push before the component build() pass";

    // MD defers the component build() pass to the first run; one no-op step is
    // enough to fire it and read back what the consumer saw.
    auto frame = make_trivial_frame();
    sim.run(frame, /*n_steps=*/1);
    EXPECT_EQ(consumer.build_calls, 1);
    EXPECT_TRUE(consumer.dt_known_at_build) << "the pushed dt must be visible inside the consumer's build()";
}

/// A consumer mounted between runs receives the clock before its own build.
TEST(Driver, RunPushesTimestepToLiveAddedConsumerBeforeItsBuild)
{
    atv_test::NoOpForce force;
    TimestepConsumerStub consumer{"live_consumer", true};
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_observer_ref(force);
    auto frame = make_trivial_frame();
    sim.run(frame, 0);
    sim.set_observer_ref(consumer);
    sim.run(frame, 0);
    EXPECT_EQ(consumer.build_calls, 1);
    EXPECT_TRUE(consumer.dt_known_at_build);
    EXPECT_DOUBLE_EQ(consumer.received_dt_fs, kDt);
}

/// A second provider mounted between runs is refused before any dispatch.
TEST(Driver, RunRejectsLiveAddedSecondTimestepProvider)
{
    TimestepProviderStub first{"first", kDt};
    TimestepProviderStub second{"second", kDt};
    atv_test::NoOpForce force;
    cpu::md::MD sim;
    sim.on(md::Phase::initial_integrate).add_ref(first);
    sim.set_observer_ref(force);
    auto frame = make_trivial_frame();
    sim.run(frame, 0);
    sim.on(md::Phase::final_integrate).add_ref(second);
    EXPECT_THROW(sim.run(frame, 1), std::runtime_error);
}

// ════ requires_tag_index ════════════════════════════════════════════════════

/// The driver reports a tag-index need exactly when one of its components
/// declares one (a parent reads this through the nested slot).
TEST(Driver, RequiresTagIndexReflectsItsComponents)
{
    cpu::Evaluate without;
    without.set_evaluator(TagNamingPotential{false});
    EXPECT_FALSE(without.requires_tag_index());

    cpu::Evaluate with;
    with.set_evaluator(TagNamingPotential{true});
    EXPECT_TRUE(with.requires_tag_index());
}

// ════ require_*: the role gates the presets' validation calls ══════════════

TEST(Driver, RequireEnergyOrForceAcceptsPotentialOrProbeOnlySource)
{
    {
        cpu::Evaluate eval; // probe-only energy source, not a Potential kind
        StubProbeEnergy energy;
        eval.on(evaluate::Phase::evaluate).add_ref(energy);
        EXPECT_NO_THROW(eval.build());
    }
    {
        cpu::Evaluate e;
        StubEnergyEvaluator energy;
        e.on(evaluate::Phase::evaluate).add_ref(energy);
        EXPECT_NO_THROW(e.build());
    }
#ifdef ATV_HAS_MINIMIZER
    {
        cpu::minimizer::Minimize o;
        StubOptimizer opt;
        StubEnergyEvaluator energy;
        o.on(minimizer::Phase::search_direction).add_ref(opt);
        o.on(minimizer::Phase::force).add_ref(energy);
        EXPECT_NO_THROW(o.build());
    }
#endif
}

TEST(Driver, RequireEnergyOrForceRejectsBareComponent)
{
    {
        cpu::Evaluate eval;
        StubBareInfra bare;
        eval.on(evaluate::Phase::evaluate).add_ref(bare);
        expect_build_error(eval, "energy or force source");
    }
#ifdef ATV_HAS_MINIMIZER
    {
        cpu::minimizer::Minimize o;
        StubOptimizer opt;
        StubBareInfra infra;
        o.on(minimizer::Phase::search_direction).add_ref(opt);
        o.on(minimizer::Phase::end_of_step).add_ref(infra);
        expect_build_error(o, "energy or force source");
    }
#endif
}

TEST(Driver, RequireForceAcceptsPotentialOrProbeOnlyForce)
{
    {
        cpu::md::MD sim;
        StubIntegrator integ;
        StubProbeForce force;
        sim.on(md::Phase::initial_integrate).add_ref(integ);
        sim.on(md::Phase::force).add_ref(force);
        EXPECT_NO_THROW(sim.build());
    }
    {
        cpu::md::MD sim;
        StubIntegrator integ;
        StubForceEvaluator force;
        sim.on(md::Phase::initial_integrate).add_ref(integ);
        sim.on(md::Phase::force).add_ref(force);
        EXPECT_NO_THROW(sim.build());
    }
}

TEST(Driver, RequireForceRejectsSourceWithoutForce)
{
    {
        SCOPED_TRACE("energy-only probe");
        cpu::md::MD sim;
        StubIntegrator integ;
        StubProbeEnergy energy;
        sim.on(md::Phase::initial_integrate).add_ref(integ);
        sim.on(md::Phase::force).add_ref(energy);
        expect_build_error(sim, "force source");
    }
    {
        SCOPED_TRACE("bare component");
        cpu::md::MD sim;
        StubIntegrator integ;
        StubBareInfra bare;
        sim.on(md::Phase::initial_integrate).add_ref(integ);
        sim.on(md::Phase::force).add_ref(bare);
        expect_build_error(sim, "force source");
    }
}

/// MD's own `install_defaults()` injects infrastructure only — never a
/// component that would satisfy the required Integrator role.
TEST(Driver, RequireIntegratorRejectsDriverWithoutIntegrator)
{
    {
        cpu::md::MD sim;
        StubProbeForce force;
        sim.on(md::Phase::force).add_ref(force);
        expect_build_error(sim, "Integrator");
    }
    {
        cpu::md::MD sim;
        StubForceEvaluator force;
        sim.on(md::Phase::force).add_ref(force);
        expect_build_error(sim, "Integrator");
    }
}

#ifdef ATV_HAS_MINIMIZER
TEST(Driver, RequireOptimizerRejectsDriverWithoutOptimizer)
{
    {
        cpu::minimizer::Minimize opt;
        StubProbeEnergy energy;
        opt.on(minimizer::Phase::force).add_ref(energy);
        expect_build_error(opt, "Optimizer");
    }
    {
        cpu::minimizer::Minimize o;
        StubForceEvaluator force;
        o.on(minimizer::Phase::force).add_ref(force);
        expect_build_error(o, "Optimizer");
    }
}
#endif

// ════ Categorical setters: ownership and the workflow-kind gate ════════════

TEST(Driver, SetEvaluatorOwnsRvalue)
{
    auto state = std::make_shared<ProbeState>();
    {
        cpu::Evaluate eval;
        eval.set_evaluator(LifetimeProbe{state});
        eval.build();
        cpu::Frame frame(1);
        eval.run(frame);
        EXPECT_EQ(state->builds, 1);
        EXPECT_EQ(state->launches, 1);
        EXPECT_EQ(state->destroys, 0);
    }
    EXPECT_EQ(state->destroys, 1);
}

TEST(Driver, SetEvaluatorTakesOwnershipOfUniquePointer)
{
    auto state = std::make_shared<ProbeState>();
    {
        cpu::Evaluate eval;
        eval.set_evaluator(std::make_unique<LifetimeProbe>(state));
        eval.build();
        cpu::Frame frame(1);
        eval.run(frame);
        EXPECT_EQ(state->launches, 1);
        EXPECT_EQ(state->destroys, 0);
    }
    EXPECT_EQ(state->destroys, 1);
}

TEST(Driver, SetEvaluatorRejectsNullUniquePointer)
{
    cpu::Evaluate eval;
    std::unique_ptr<LifetimeProbe> null_probe;
    EXPECT_THROW(eval.set_evaluator(std::move(null_probe)), std::invalid_argument);
}

TEST(Driver, SetEvaluatorRefBorrows)
{
    auto state = std::make_shared<ProbeState>();
    {
        LifetimeProbe probe(state);
        {
            cpu::Evaluate eval;
            eval.set_evaluator_ref(probe);
            eval.build();
            cpu::Frame frame(1);
            eval.run(frame);
            EXPECT_EQ(state->launches, 1);
        }
        EXPECT_EQ(state->destroys, 0);
    }
    EXPECT_EQ(state->destroys, 1);
}

#ifdef ATV_HAS_POTENTIALS
/// A second evaluator of the same class replaces the first (weak: only the
/// absence of a throw is asserted).
TEST(Driver, SetEvaluatorAcceptsSecondCallOfSameType)
{
    cpu::md::MD sim;
    EXPECT_NO_THROW(sim.set_evaluator(cpu::PairLJCut{0.0104, 3.4, 6.0}));
    EXPECT_NO_THROW(sim.set_evaluator(cpu::PairLJCut{0.0104, 3.4, 6.0}));
}
#endif

#ifdef ATV_HAS_NEIGHBOR
/// Same-name idempotent path (weak: only the absence of a throw is
/// asserted; the different-name rejection is not covered).
TEST(Driver, SetNeighborAcceptsSecondCallOfSameType)
{
    cpu::md::MD sim;
    EXPECT_NO_THROW(sim.set_neighbor(cpu::md::NeighborList<>{6.0, 0.3}));
    EXPECT_NO_THROW(sim.set_neighbor(cpu::md::NeighborList<>{6.0, 0.3}));
}
#endif

#ifdef ATV_HAS_SEMIEMPIRICAL
/// AIMD-style explicit force binding: `set_evaluator` binds at the loop's
/// eval phase and does not consult `default_bindings`, so a nested
/// electronic method is legal on MD's force slot.
TEST(Driver, SetEvaluatorAcceptsNestedElectronicMethod)
{
    cpu::md::MD sim;
    EXPECT_NO_THROW(sim.set_evaluator(cpu::semiempirical::AM1{}));
}
#endif

/// `set_observer` binds through `default_bindings()` and refuses bindings of
/// another workflow, naming BOTH workflows.
TEST(Driver, SetObserverRejectsForeignKindBindings)
{
    {
        cpu::Evaluate ev;
        try
        {
            ev.set_observer(cpu::md::VelocityVerlet{0.01});
            ADD_FAILURE() << "expected throw — MD-kind default bindings "
                             "registered into an Evaluate driver";
        }
        catch (const std::runtime_error& e)
        {
            EXPECT_TRUE(message_mentions(e, "MD")) << e.what();
            EXPECT_TRUE(message_mentions(e, "Evaluate")) << e.what();
        }
    }
#ifdef ATV_HAS_MINIMIZER
    {
        cpu::minimizer::Minimize opt;
        try
        {
            opt.set_observer(cpu::md::VelocityVerlet{0.01});
            ADD_FAILURE() << "expected throw — MD-kind default bindings "
                             "registered into a Minimize driver";
        }
        catch (const std::runtime_error& e)
        {
            EXPECT_TRUE(message_mentions(e, "MD")) << e.what();
            EXPECT_TRUE(message_mentions(e, "Minimizer")) << e.what();
        }
    }
#endif
#ifdef ATV_HAS_PATH
    {
        cpu::md::MD sim;
        try
        {
            sim.set_observer(cpu::path::NebCoupling{1.0});
            ADD_FAILURE() << "MD accepted a Path-kind component";
        }
        catch (const std::exception& e)
        {
            EXPECT_TRUE(message_mentions(e, "Path")) << e.what();
            EXPECT_TRUE(message_mentions(e, "MD")) << e.what();
        }
    }
    {
        cpu::PathDriver neb;
        try
        {
            neb.set_observer(cpu::md::VelocityVerlet{1.0});
            ADD_FAILURE() << "Path accepted an MD-kind component";
        }
        catch (const std::exception& e)
        {
            EXPECT_TRUE(message_mentions(e, "MD")) << e.what();
            EXPECT_TRUE(message_mentions(e, "Path")) << e.what();
        }
    }
#endif
}

TEST(Driver, SetObserverRefRejectsForeignKindBindings)
{
    cpu::md::MD sim;
    EvaluateKindProbe probe;
    try
    {
        sim.set_observer_ref(probe);
        FAIL() << "expected throw — Evaluate-kind default bindings "
                  "registered into an MD driver";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_TRUE(message_mentions(e, "Evaluate")) << e.what();
        EXPECT_TRUE(message_mentions(e, "MD")) << e.what();
    }
}

// ════ Criteria: registration and poll_criteria_ ════════════════════════════

/// A polled criterion is built and destroyed with the plan's components
/// (`Plan::lifecycle_only`), and `unfix` removes it from the plan.
TEST(Driver, AddCriterionRefJoinsComponentLifecycle)
{
    class Criterion : public cpu::Criterion
    {
      public:
        [[nodiscard]] std::string name() const override { return "polled_lifetime"; }
        void launch(const cpu::LaunchContext& /*ctx*/) override {}
        Verdict verdict(const cpu::LoopState& /*state*/) override { return Verdict::Continue; }
        void build(const cpu::BuildContext& /*ctx*/) override { ++builds; }
        void destroy(const cpu::DestroyContext& /*ctx*/) override { ++destroys; }
        int builds = 0, destroys = 0;
    } criterion;
    auto state = std::make_shared<ProbeState>();
    cpu::Evaluate eval;
    eval.set_evaluator(LifetimeProbe{state});
    eval.add_criterion_ref(criterion);
    eval.build();
    cpu::Frame frame(2);
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(eval.plan());
    runtime.set_frame(frame);
    runtime.build_components();
    EXPECT_EQ(criterion.builds, 1);
    runtime.destroy_components();
    EXPECT_EQ(criterion.destroys, 1);
    eval.unfix("polled_lifetime");
    EXPECT_TRUE(eval.plan().lifecycle_only.empty());
    for (const auto* component : eval.plan().components())
        EXPECT_NE(component, &criterion);
}

/// Both registration forms (owned rvalue, borrowed lvalue) are polled once per
/// iteration, AFTER the stages of that iteration; Continue never ends a loop.
TEST(Driver, PollCriteriaRunsOncePerIterationAfterStages)
{
    cpu::Frame frame = make_trivial_frame();

    StageProbe stage;
    ContinueCriterion watcher{&stage};

    ScfPhaseProbe probe;
    probe.on(scf::Phase::fock).add_ref(stage);
    probe.add_criterion(ContinueCriterion{nullptr});
    probe.add_criterion_ref(watcher);
    probe.build();

    const int iters = probe.run(frame, /*budget=*/3);

    EXPECT_EQ(stage.launches, iters);
    EXPECT_EQ(watcher.polls, iters);
    EXPECT_EQ(watcher.stage_at_first_poll, 1) << "the driver polled the criterion before running the iteration's "
                                                 "stages";
}

/// A Converged vote ends the loop, and only the driver's poll flips
/// `converged()` and names the `stop_reason()`.
TEST(Driver, PollCriteriaSetsConvergedAndStopReason)
{
    cpu::Frame frame = make_trivial_frame();

    // Continue on polls 0,1 then Converged on poll 2 — the loop ends on
    // iteration 2.
    ConvergeAfter crit{/*at=*/2};

    ScfPhaseProbe probe;
    probe.add_criterion_ref(crit);
    probe.build();

    const int iters = probe.run(frame, /*budget=*/10);

    EXPECT_EQ(iters, 3) << "budget was not exhausted; the criterion ended the loop";
    EXPECT_EQ(crit.polls, 3);
    EXPECT_TRUE(probe.converged());
    EXPECT_EQ(probe.stop_reason(), "converge_after");

    // Control: a Continue-only run leaves converged() false.
    StageProbe stage2;
    ContinueCriterion never{&stage2};
    ScfPhaseProbe probe2;
    probe2.add_criterion_ref(never);
    probe2.build();
    const int iters2 = probe2.run(frame, /*budget=*/4);
    EXPECT_EQ(iters2, 4);
    EXPECT_FALSE(probe2.converged());
    EXPECT_TRUE(probe2.stop_reason().empty());
}

/// Every convergence requirement must agree, whatever the registration order:
/// atomic equilibrium does not imply cell equilibrium (and vice versa), and a
/// force tolerance cannot bypass a partially converged replica chain.
TEST(Driver, PollCriteriaRequiresEveryConvergenceCriterion)
{
    for (bool reverse : {false, true})
    {
        SCOPED_TRACE(reverse ? "pressure first" : "force first");
        PollDriver driver;
        if (reverse)
        {
            driver.add_criterion(cpu::PressureConverged{0, 0.1});
            driver.add_criterion(cpu::ForceConverged{});
        }
        else
        {
            driver.add_criterion(cpu::ForceConverged{});
            driver.add_criterion(cpu::PressureConverged{0, 0.1});
        }
        cpu::Frame frame(1);
        frame.box = cpu::Box::cubic(1);
        cpu::Context context;
        frame.meta.get(kStress)[0] = 3;
        EXPECT_EQ(driver.poll_criteria_(0, frame, context), Verdict::Continue);
        EXPECT_TRUE(driver.mutable_outer_status().reason.empty());
        frame.meta.get(kStress)[0] = 0;
        driver.metrics().max_force = 1;
        EXPECT_EQ(driver.poll_criteria_(1, frame, context), Verdict::Continue);
        driver.metrics().max_force = 0;
        EXPECT_EQ(driver.poll_criteria_(2, frame, context), Verdict::Converged);
        EXPECT_TRUE(driver.mutable_outer_status().converged);
    }
    {
        SCOPED_TRACE("force + all replicas");
        PollDriver driver;
        driver.add_criterion(cpu::ForceConverged{});
        driver.add_criterion(cpu::AllReplicasConverged{});
        cpu::Frame frame(1);
        cpu::Context context;
        driver.metrics().replicas_converged = 0.5;
        EXPECT_EQ(driver.poll_criteria_(0, frame, context), Verdict::Continue);
        driver.metrics().replicas_converged = 1;
        EXPECT_EQ(driver.poll_criteria_(1, frame, context), Verdict::Converged);
    }
}

TEST(Driver, PollCriteriaPreservesComponentStopAndStillPollsEveryCriterion)
{
    AlwaysStop guard;
    AlwaysConverged requirement;
    PollDriver driver;
    driver.add_criterion_ref(guard);
    driver.add_criterion_ref(requirement);
    cpu::Frame frame(1);
    cpu::Context context;
    auto& status = driver.mutable_outer_status();
    status.stop_requested = true;
    status.reason = "component";
    EXPECT_EQ(driver.poll_criteria_(0, frame, context), Verdict::Stop);
    EXPECT_EQ(status.reason, "component");
    EXPECT_FALSE(status.converged);
    EXPECT_EQ(guard.polls, 1);
    EXPECT_EQ(requirement.polls, 1);
}

/// A stop guard is neutral until it stops; then Stop beats Converged in the
/// same iteration, whatever the registration order, and the stopping
/// criterion is credited as the reason.
TEST(Driver, PollCriteriaLetsStopOverrideConverged)
{
    {
        SCOPED_TRACE("guard registered first");
        PollDriver driver;
        driver.add_criterion(cpu::StopOnNaN{});
        driver.add_criterion(cpu::ForceConverged{});
        cpu::Frame frame(1);
        cpu::Context context;
        EXPECT_EQ(driver.poll_criteria_(0, frame, context), Verdict::Converged);
        driver.metrics().energy = std::numeric_limits<double>::quiet_NaN();
        EXPECT_EQ(driver.poll_criteria_(1, frame, context), Verdict::Stop);
        EXPECT_FALSE(driver.mutable_outer_status().converged);
        EXPECT_EQ(driver.mutable_outer_status().reason, "stop_on_nan");
    }
    {
        SCOPED_TRACE("convergence registered first");
        cpu::Frame frame = make_trivial_frame();
        AlwaysConverged converged_vote;
        AlwaysStop stop_vote;
        ScfPhaseProbe probe;
        probe.add_criterion_ref(converged_vote);
        probe.add_criterion_ref(stop_vote);
        probe.build();
        const int iters = probe.run(frame, /*budget=*/5);
        EXPECT_EQ(iters, 1) << "the loop ended on the first iteration";
        EXPECT_FALSE(probe.converged());
        EXPECT_EQ(probe.stop_reason(), "always_stop");
    }
}

/// With no criterion, or with stop-only guards, a loop never converges.
TEST(Driver, PollCriteriaDoesNotConvergeWithoutConvergenceCriterion)
{
    PollDriver driver;
    cpu::Frame frame(1);
    cpu::Context context;
    EXPECT_EQ(driver.poll_criteria_(0, frame, context), Verdict::Continue);
    driver.add_criterion(StopWhenTooHot{1000});
    EXPECT_FALSE(driver.has_convergence_criterion());
    context.md.n_dof_global = 3;
    EXPECT_EQ(driver.poll_criteria_(1, frame, context), Verdict::Continue);
    frame.meta.get(kKinetic) = 3 * units::UnitSystem::lj().boltzmann_constant() * 1000;
    EXPECT_EQ(driver.poll_criteria_(2, frame, context), Verdict::Stop);
}

TEST(Driver, PollCriteriaRejectsConvergedFromGuard)
{
    PollDriver driver;
    driver.add_criterion(UndeclaredSuccess{});
    cpu::Frame frame(1);
    cpu::Context context;
    EXPECT_THROW(driver.poll_criteria_(0, frame, context), std::logic_error);
    EXPECT_FALSE(driver.mutable_outer_status().converged);
}

// ════ run(): failure unwinding ═════════════════════════════════════════════

TEST(Driver, RunDestroysComponentsWhileFrameLivesAfterLaunchFailure)
{
    FailingLifecycleProbe probe;
    cpu::Evaluate driver;
    driver.set_evaluator_ref(probe);
    driver.build();
    {
        cpu::Frame transient(2);
        EXPECT_THROW(driver.run(transient), std::runtime_error);
        EXPECT_EQ(probe.destroys, 1);
        EXPECT_EQ(probe.observed_rows, 2u);
    }
    probe.fail_launch = false;
    cpu::Frame next(3);
    EXPECT_NO_THROW(driver.run(next));
    EXPECT_EQ(probe.builds, 2);
    EXPECT_EQ(probe.destroys, 2);
    EXPECT_EQ(probe.observed_rows, 3u);
    EXPECT_NO_THROW(driver.shutdown());
    EXPECT_EQ(probe.destroys, 2);
}

TEST(Driver, RunUnwindsPartialBuildFailureBeforeRetry)
{
    FailingLifecycleProbe first;
    FailingLifecycleProbe second;
    first.fail_launch = second.fail_launch = false;
    second.fail_build = true;
    cpu::Evaluate driver;
    driver.on(evaluate::Phase::evaluate).add_ref(first, 0);
    driver.on(evaluate::Phase::evaluate).add_ref(second, 1);
    driver.build();
    cpu::Frame frame(1);
    EXPECT_THROW(driver.run(frame), std::runtime_error);
    EXPECT_EQ(first.builds, 1);
    EXPECT_EQ(first.destroys, 1);
    EXPECT_EQ(second.destroys, 0); // build never completed
    second.fail_build = false;
    EXPECT_NO_THROW(driver.run(frame));
    EXPECT_EQ(first.builds, 2);
    EXPECT_EQ(first.destroys, 2);
    EXPECT_EQ(second.destroys, 1);
}

TEST(Driver, RunDetachesNestedChildAfterFailure)
{
    FailingLifecycleProbe shared;
    DirectScfLoop child;
    DirectScfLoop parent;
    child.on(scf::Phase::check).add_ref(shared);
    parent.on(scf::Phase::fock).add_ref(shared);
    parent.on(scf::Phase::check).add_ref(child, 0, 1);
    parent.build();
    cpu::Frame frame(1);
    // Throw inside the child rather than the parent's first shared binding.
    shared.fail_launch = false;
    class Throwing : public cpu::Component
    {
      public:
        bool fail = true;
        [[nodiscard]] std::string name() const override { return "nested_throwing"; }
        void launch(const cpu::LaunchContext& /*ctx*/) override
        {
            if (fail)
                throw std::runtime_error("nested failure");
        }
    } throwing;
    child.on(scf::Phase::check).add_ref(throwing, 1);
    EXPECT_THROW(parent.run(frame), std::runtime_error);
    EXPECT_EQ(shared.builds, 1);
    EXPECT_EQ(shared.destroys, 1);
    EXPECT_NO_THROW(child.shutdown()); // no stale parent Runtime attachment
    throwing.fail = false;
    EXPECT_NO_THROW(parent.run(frame));
    EXPECT_EQ(shared.builds, 2);
    EXPECT_EQ(shared.destroys, 2);
}

TEST(Driver, RunBuildsChildSharedAcrossStagesOnce)
{
    class Probe : public cpu::Component
    {
      public:
        int builds = 0, destroys = 0, launches = 0;
        [[nodiscard]] std::string name() const override { return "shared_nested_probe"; }
        void build(const cpu::BuildContext& /*ctx*/) override { ++builds; }
        void launch(const cpu::LaunchContext& /*ctx*/) override { ++launches; }
        void destroy(const cpu::DestroyContext& /*ctx*/) override { ++destroys; }
    } probe;
    DirectScfLoop child;
    DirectScfLoop parent;
    child.on(scf::Phase::check).add_ref(probe);
    parent.on(scf::Phase::fock).add_ref(child, 0, 0);
    parent.on(scf::Phase::diagonalize).add_ref(child, 0, 2);
    parent.build();
    cpu::Frame frame(1);
    EXPECT_NO_THROW(parent.run(frame));
    EXPECT_EQ(probe.builds, 1);
    EXPECT_EQ(probe.launches, 2);
    EXPECT_EQ(probe.destroys, 1);
    EXPECT_NO_THROW(child.shutdown());
    EXPECT_NO_THROW(parent.run(frame));
    EXPECT_EQ(probe.builds, 2);
    EXPECT_EQ(probe.launches, 4);
    EXPECT_EQ(probe.destroys, 2);
}

// ════ The live mount table: begin_run_, unfix, shutdown ════════════════════

/// A live component bound to one more phase gets the binding at the next
/// run without being built a second time.
TEST(Driver, BeginRunBindsNewPhaseOfLiveComponentWithoutRebuilding)
{
    auto frame = make_trivial_frame();
    StubIntegrator integ;
    StubProbeForce force;
    CountedObs obs;
    class LiveMD : public cpu::md::MD
    {
      public:
        using cpu::md::MD::begin_run_;
        using cpu::md::MD::flush_live_;
    } sim;
    sim.on(md::Phase::initial_integrate).add_ref(integ);
    sim.on(md::Phase::force).add_ref(force);
    sim.on(md::Phase::end_of_step).add_ref(obs);
    sim.build();
    sim.begin_run_(frame);
    sim.on(md::Phase::post_force).add_ref(obs);
    sim.begin_run_(frame);
    int bindings = 0;
    for (const auto& slot : sim.plan().slots)
    {
        for (const auto& op : slot.ops)
            bindings += static_cast<int>(op.component == &obs);
    }
    EXPECT_EQ(bindings, 2);
    EXPECT_EQ(obs.builds, 1);
    sim.flush_live_();
    EXPECT_EQ(obs.destroys, 1);
}

/// A binding added to (or unfixed from) a mounted child is built (or
/// destroyed) on the shared Runtime before the parent's next dispatch.
TEST(Driver, BeginRunRefreshesNestedLiveBindings)
{
    using P = sampling::Phase;
    cpu::Frame frame(1);
    LifecycleProbe first("first");
    LifecycleProbe added("added");
    LiveLoop child;
    LiveLoop parent;
    child.on(P::energy).add_ref(first);
    parent.on(P::energy).add_ref(child, 0, 1);
    parent.build();
    parent.begin_run_(frame);
    EXPECT_EQ(first.builds, 1);
    child.on(P::energy).add_ref(added);
    parent.begin_run_(frame);
    EXPECT_EQ(first.builds, 1);
    EXPECT_EQ(added.builds, 1);
    parent.runtime().step_stage(slot_of(P::energy), 0);
    EXPECT_EQ(added.launches, 1);
    child.unfix("first");
    EXPECT_EQ(first.destroys, 1);
    parent.begin_run_(frame);
    parent.runtime().step_stage(slot_of(P::energy), 1);
    EXPECT_EQ(first.launches, 1);
    EXPECT_EQ(added.launches, 2);
    parent.flush_live_();
    EXPECT_EQ(first.destroys, 1);
    EXPECT_EQ(added.destroys, 1);
}

/// A constraint mounted on a live run whose ghost contract fails to refresh
/// is retried at the next run, which then publishes its DOF reduction.
TEST(Driver, BeginRunRetriesFailedConstraintRefresh)
{
    class LiveMD : public cpu::md::MD
    {
      public:
        using cpu::md::MD::begin_run_;
        using cpu::md::MD::flush_live_;
        int dof() const { return this->backend_->context().md.n_dof_global; }
    } sim;
    class Constraint : public cpu::Component, public cpu::ConstraintProvider
    {
      public:
        [[nodiscard]] std::string name() const override { return "live_constraint"; }
        void launch(const cpu::LaunchContext& /*ctx*/) override {}
        [[nodiscard]] const cpu::ConstraintProvider* as_constraint() const override { return this; }
        [[nodiscard]] int n_constraints(const cpu::Context& /*ctx*/, const cpu::Frame& /*frame*/) const override
        {
            return 1;
        }
        void count_constraints_by_type(const cpu::Context& /*ctx*/, const cpu::Frame& /*frame*/,
                                       std::vector<BigInt>& by_type) const override
        {
            cpu::tally_constraints(by_type, 0, 1);
        }
        [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
        {
            static constexpr GhostField invalid[] = {
                GhostField::read_stable("missing", ColDType::Storage, 1, "live_constraint")};
            return fail ? std::span<const GhostField>(invalid) : std::span<const GhostField>{};
        }
        bool fail = true;
    } constraint;
    auto frame = make_trivial_frame(2);
    StubIntegrator integrator;
    StubProbeForce force;
    sim.on(md::Phase::initial_integrate).add_ref(integrator);
    sim.on(md::Phase::force).add_ref(force);
    sim.build();
    sim.begin_run_(frame);
    const int initial = sim.dof();
    sim.on(md::Phase::post_force).add_ref(constraint);
    // An explicit compile while live must not hide the pending contract
    // refresh.
    sim.build();
    EXPECT_THROW(sim.begin_run_(frame), std::runtime_error);
    constraint.fail = false;
    EXPECT_NO_THROW(sim.begin_run_(frame));
    EXPECT_EQ(sim.dof(), initial - 1);
    sim.flush_live_();
}

TEST(Driver, UnfixDestroysAndUnmountsComponent)
{
    cpu::md::MD sim;
    StubIntegrator integ;
    StubProbeForce force;
    CountedObs obs;
    sim.on(md::Phase::initial_integrate).add_ref(integ);
    sim.on(md::Phase::force).add_ref(force);
    sim.on(md::Phase::end_of_step).add_ref(obs);
    sim.build();
    auto frame = make_trivial_frame();
    sim.run(frame, 1);
    EXPECT_EQ(obs.launches, 1);
    sim.unfix("counted_obs");
    EXPECT_EQ(obs.destroys, 1);
    EXPECT_FALSE(sim.is_mounted(PluginIdentity{&obs}));
    sim.run(frame, 1);
    EXPECT_EQ(obs.launches, 1);
}

/// One object bound at two phases is one plugin, not two namesakes: `unfix`
/// takes it out of every slot and destroys it once.
TEST(Driver, UnfixRemovesEveryBindingOfOneComponent)
{
    cpu::md::MD sim;
    StubIntegrator integ;
    StubProbeForce force;
    CountedObs obs;
    sim.on(md::Phase::initial_integrate).add_ref(integ);
    sim.on(md::Phase::force).add_ref(force);
    sim.on(md::Phase::post_force).add_ref(obs);
    sim.on(md::Phase::end_of_step).add_ref(obs);
    sim.build();
    auto frame = make_trivial_frame();
    sim.run(frame, 0);
    EXPECT_EQ(obs.builds, 1);
    EXPECT_EQ(obs.launches, 0);
    EXPECT_NO_THROW(sim.unfix("counted_obs"));
    EXPECT_EQ(obs.destroys, 1);
    EXPECT_FALSE(sim.is_mounted(PluginIdentity{&obs}));
    for (const auto& slot : sim.plan().slots)
    {
        for (const auto& op : slot.ops)
            EXPECT_NE(op.component, &obs);
    }
}

TEST(Driver, UnfixRejectsUnknownName)
{
    cpu::md::MD sim;
    StubIntegrator integ;
    StubProbeForce force;
    sim.on(md::Phase::initial_integrate).add_ref(integ);
    sim.on(md::Phase::force).add_ref(force);
    sim.build();
    try
    {
        sim.unfix("nope");
        FAIL();
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("no plugin named"), std::string::npos) << e.what();
    }
}

TEST(Driver, UnfixRejectsRemovingLastForceSource)
{
    cpu::md::MD sim;
    StubIntegrator integ;
    StubProbeForce force;
    sim.on(md::Phase::initial_integrate).add_ref(integ);
    sim.on(md::Phase::force).add_ref(force);
    sim.build();
    try
    {
        sim.unfix("stub_probe_force");
        FAIL();
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("missing required"), std::string::npos) << e.what();
        EXPECT_TRUE(std::string(e.what()).find("force source") != std::string::npos ||
                    std::string(e.what()).find("set_evaluator") != std::string::npos ||
                    std::string(e.what()).find("on(") != std::string::npos)
            << e.what();
    }
    EXPECT_FALSE(sim.is_mounted(PluginIdentity{&force}));
}

TEST(Driver, UnfixRejectsCallDuringLaunch)
{
    cpu::md::MD sim;
    StubIntegrator integ;
    StubProbeForce force;
    CountedObs obs;
    LaunchUnfixer unfixer;
    unfixer.host = &sim;
    sim.on(md::Phase::initial_integrate).add_ref(integ);
    sim.on(md::Phase::force).add_ref(force);
    sim.on(md::Phase::end_of_step).add_ref(obs);
    sim.on(md::Phase::end_of_step).add_ref(unfixer);
    sim.build();
    auto frame = make_trivial_frame();
    EXPECT_THROW(sim.run(frame, 1), std::logic_error);
    EXPECT_TRUE(sim.is_mounted(PluginIdentity{&obs}));
}

TEST(Driver, ShutdownReleasesLiveComponentsAndAllowsRestart)
{
    using P = sampling::Phase;
    cpu::Frame frame(1);
    LifecycleProbe probe("shutdown_probe");
    LiveLoop loop;
    loop.on(P::energy).add_ref(probe);
    loop.build();
    loop.begin_run_(frame);
    probe.action = [&] { loop.shutdown(); };
    EXPECT_THROW(loop.runtime().step_stage(slot_of(P::energy), 0), std::logic_error);
    // Shutdown itself is refused during dispatch. Its escaping exception
    // aborts the Driver-owned run while all mounted objects still live.
    EXPECT_EQ(probe.destroys, 1);
    EXPECT_TRUE(loop.runtime().failed());
    probe.action = {};
    EXPECT_NO_THROW(loop.begin_run_(frame));
    EXPECT_EQ(probe.builds, 2);
    EXPECT_NO_THROW(loop.runtime().step_stage(slot_of(P::energy), 0));
    EXPECT_EQ(probe.destroys, 1);
    ATV::Driver<P, cpu::device_tag>& base = loop;
    base.shutdown();
    EXPECT_EQ(probe.destroys, 2);
    EXPECT_NO_THROW(loop.build());
    loop.begin_run_(frame);
    EXPECT_EQ(probe.builds, 3);
    loop.shutdown();
    loop.shutdown();
    EXPECT_EQ(probe.destroys, 3);
}

TEST(Driver, ShutdownRejectsMountedChild)
{
    using P = sampling::Phase;
    cpu::Frame frame(1);
    LifecycleProbe probe("nested_shutdown_probe");
    LiveLoop child;
    LiveLoop parent;
    child.on(P::energy).add_ref(probe);
    parent.on(P::energy).add_ref(child, 0, 1);
    parent.build();
    parent.begin_run_(frame);
    EXPECT_THROW(child.shutdown(), std::logic_error);
    EXPECT_EQ(probe.destroys, 0);
    parent.shutdown();
    EXPECT_EQ(probe.destroys, 1);
    EXPECT_NO_THROW(child.shutdown());
}

// ════ Nesting: build_on, run_nested ════════════════════════════════════════

/// A node built on one Runtime cannot be acquired by another parent's.
TEST(Driver, BuildOnRejectsSecondRuntime)
{
    FailingLifecycleProbe probe;
    probe.fail_launch = false;
    DirectScfLoop child;
    DirectScfLoop other_parent;
    child.on(scf::Phase::check).add_ref(probe);
    child.build();
    cpu::Frame frame(1);
    cpu::Runtime original;
    original.init();
    original.load(child.plan());
    original.set_frame(frame);
    child.build_on(original);
    other_parent.on(scf::Phase::fock).add_ref(child, 0, 0);
    other_parent.on(scf::Phase::check).add_ref(child, 0, 1);
    other_parent.build();
    EXPECT_THROW(other_parent.run(frame), std::logic_error);
    EXPECT_EQ(probe.builds, 1);
    EXPECT_EQ(probe.destroys, 0);
    EXPECT_NO_THROW(child.run_nested(original.context(), frame, 1));
    child.destroy_on(original);
    EXPECT_EQ(probe.destroys, 1);
}

/// A nested loop that throws still hands the parent back its loop status,
/// metrics and resolution window.
TEST(Driver, RunNestedRestoresParentLoopOnException)
{
    class Throwing : public cpu::Component
    {
      public:
        [[nodiscard]] std::string name() const override { return "throwing"; }
        void launch(const cpu::LaunchContext& /*ctx*/) override { throw std::runtime_error("nested failure"); }
    } throwing;
    class Loop : public cpu::Driver<scf::Phase>
    {
        void validate_components() const override {}
    } inner;
    inner.on(scf::Phase::check).add_ref(throwing);
    inner.build();
    auto frame = make_trivial_frame();
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(inner.plan());
    runtime.set_frame(frame);
    IterationStatus parent_status;
    ConvergenceMetrics parent_metrics;
    runtime.context().loop.status = &parent_status;
    runtime.context().loop.metrics = &parent_metrics;
    frame.begin_resolution_window(123);
    const auto before = frame.resolution_window();
    EXPECT_THROW(inner.run_nested(runtime.context(), frame, 1), std::runtime_error);
    EXPECT_EQ(runtime.context().loop.status, &parent_status);
    EXPECT_EQ(runtime.context().loop.metrics, &parent_metrics);
    const auto after = frame.resolution_window();
    EXPECT_EQ(after.active, before.active);
    EXPECT_EQ(after.budget, before.budget);
    EXPECT_EQ(after.count, before.count);
}

/// Inner convergence does NOT stop the outer loop: the verdict lands on the
/// child's own status, which stays inspectable after the parent run.
TEST(Driver, RunNestedKeepsConvergenceOnTheChild)
{
    cpu::Frame frame = two_atoms();

    InnerLoop inner;
    ConvergeAt converge{/*at=*/2};
    inner.on(minimizer::Phase::convergence_check).add_ref(converge);
    inner.add_criterion(cpu::ForceConverged{});

    OuterLoop outer;
    PublishForce big{1e3};
    outer.on(md::Phase::force).add_ref(big);
    outer.on(md::Phase::end_of_step).add_ref(inner, /*order=*/0, /*budget=*/10);
    outer.add_criterion(cpu::ForceConverged{});
    outer.build();

    const int outer_iters = outer.run(frame, /*budget=*/5);

    EXPECT_EQ(outer_iters, 5) << "the inner loop stopped the outer loop — the bug that "
                                 "shipped in probe 2 and again in probe 3";
    EXPECT_FALSE(outer.converged()) << "the parent adopted its child's verdict; status is not per-loop";

    EXPECT_TRUE(inner.converged());
    EXPECT_EQ(inner.stop_reason(), "force_converged");
}

/// One Runtime for the whole tree: the child builds and launches on the
/// parent's Runtime, decomposition and frame.
TEST(Driver, RunNestedSharesParentRuntime)
{
    cpu::Frame frame = two_atoms();

    InnerLoop inner;
    RuntimeProbe inner_probe;
    inner.on(minimizer::Phase::force).add_ref(inner_probe);

    OuterLoop outer;
    RuntimeProbe outer_probe;
    outer.on(md::Phase::force).add_ref(outer_probe);
    outer.on(md::Phase::end_of_step).add_ref(inner, /*order=*/0, /*budget=*/3);
    outer.build();

    outer.run(frame, /*budget=*/4);

    EXPECT_NE(inner_probe.launch_runtime, nullptr);
    EXPECT_EQ(inner_probe.launch_runtime, outer_probe.launch_runtime);
    EXPECT_EQ(inner_probe.launch_dd, outer_probe.launch_dd);
    EXPECT_EQ(inner_probe.frame_addr, outer_probe.frame_addr);
    EXPECT_EQ(inner_probe.build_runtime, outer_probe.build_runtime);
}

/// `build()` compiles plans without running them; the child is built once
/// per parent run and spends its budget on every parent iteration.
TEST(Driver, RunNestedSpendsBudgetPerParentIteration)
{
    cpu::Frame frame = two_atoms();

    InnerLoop inner;
    ConvergeAt inner_comp{/*at=*/999}; // never converges; full budget
    inner.on(minimizer::Phase::convergence_check).add_ref(inner_comp);

    OuterLoop outer;
    outer.on(md::Phase::end_of_step).add_ref(inner, /*order=*/0, /*budget=*/3);

    outer.build();
    EXPECT_EQ(inner_comp.builds, 0) << "build() compiles Plans; it must not run them";

    outer.run(frame, /*budget=*/4);

    EXPECT_EQ(inner_comp.builds, 1);
    EXPECT_EQ(inner_comp.destroys, 1);
    // 4 outer × 3 inner = 12 launches
    EXPECT_EQ(inner_comp.calls, 12);
}

/// A nested MD continues its own step counter across invocations (initial
/// forces at the current step), and restarts it when rebuilt.
TEST(Driver, RunNestedKeepsMdClockAcrossInvocations)
{
    class NestedMd : public cpu::Driver<md::Phase>
    {
        void validate_components() const override {}
    } child;
    ActionHook force;
    ActionHook observer;
    std::vector<int> setup_steps;
    std::vector<int> force_steps;
    std::vector<int> observer_steps;
    force.action = [&](const cpu::LaunchContext& ctx) {
        (ctx.runtime.exec.initializing_forces ? setup_steps : force_steps).push_back(static_cast<int>(ctx.step));
    };
    observer.action = [&](const cpu::LaunchContext& ctx) { observer_steps.push_back(static_cast<int>(ctx.step)); };
    child.on(md::Phase::force).add_ref(force);
    child.on(md::Phase::end_of_step).add_ref(observer);
    auto frame = one_atom();
    Plan<cpu::Component> parent;
    parent.kind = PhaseKind::SCF;
    fill_slots<scf::Phase>(parent);
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(parent);
    runtime.set_frame(frame);
    child.build_on(runtime);
    EXPECT_EQ(child.run_nested(runtime.context(), frame, 1), 1);
    EXPECT_EQ(child.run_nested(runtime.context(), frame, 2), 2);
    EXPECT_EQ(setup_steps, (std::vector<int>{0, 1}));
    EXPECT_EQ(force_steps, (std::vector<int>{0, 1, 2}));
    EXPECT_EQ(observer_steps, (std::vector<int>{0, 1, 2}));
    child.destroy_on(runtime);
    child.build_on(runtime);
    EXPECT_EQ(child.run_nested(runtime.context(), frame, 0), 0);
    EXPECT_EQ(setup_steps, (std::vector<int>{0, 1, 0}));
    EXPECT_EQ(observer_steps.size(), 3u);
    child.destroy_on(runtime);
}

TEST(Driver, EnableProfilingSetsLevel)
{
    cpu::Evaluate eval;
    eval.enable_profiling(ProfileLevel::scopes);
    EXPECT_EQ(eval.profile().level(), ProfileLevel::scopes);
    eval.enable_profiling(ProfileLevel::off);
    EXPECT_EQ(eval.profile().level(), ProfileLevel::off);
}

TEST(Driver, ProfileEmptyBeforeRun)
{
    cpu::Evaluate eval;
    EXPECT_EQ(eval.profile().size(), 0u);
    EXPECT_EQ(eval.profile().steps(), 0);
    EXPECT_EQ(eval.profile().backend(), "cpu");
}
