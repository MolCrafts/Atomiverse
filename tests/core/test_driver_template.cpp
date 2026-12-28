/// @file tests/core/test_driver_template.cpp
/// @brief Unit tests of core/driver_template.h (with the out-of-line member
///        definitions of core/driver_template_impl.h): the class `Driver`
///        (`run`, `summary`, `set_units`, `set_capture_buffer_bytes`, the move
///        constructor) and the class `PhaseBuilder` (`add`, `add_ref`, nested
///        mounting and the dispatch mutation lock).
///
/// `Driver` is exercised twice: over a probe `backend_traits`
/// specialisation (no backend code at all) for the backend-delegation
/// contract, and through `cpu::Driver` / `cpu::Evaluate` where a real
/// Runtime, component ownership or nested dispatch is needed.

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/capture_buffer.h"
#include "atomiverse/core/driver_template.h"
#include "atomiverse/core/driver_template_impl.h"
#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"

// ── Probe backend: the Driver <-> backend_traits contract ─────────────────

namespace
{
struct ProbeDevice
{
};
struct ProbeFrame
{
    ATV::BigInt steps = 0;
    ATV::units::Style style = ATV::units::Style::lj;
};
struct ProbeNode
{
};
struct ProbeComponent
{
    virtual ~ProbeComponent() = default;
    [[nodiscard]] virtual std::string name() const { return "probe"; }
    [[nodiscard]] ATV::Scheduling scheduling() const { return ATV::Scheduling::blocking; }
    [[nodiscard]] int frequency() const { return 0; }
};
struct ProbeBackend
{
    ATV::Profile profile_{"probe", "none"};
    void shutdown() {}
    void enable_profiling(ATV::ProfileLevel level)
    {
        profile_.set_level(level);
        profile_.reset();
    }
    [[nodiscard]] const ATV::Profile& profile() const { return profile_; }
};
} // namespace

namespace ATV
{
template <>
struct backend_traits<ProbeDevice>
{
    using component_type = ProbeComponent;
    using backend_type = ProbeBackend;
    using driver_node_type = ProbeNode;
    using frame_type = ProbeFrame;
    static constexpr const char* profile_backend = "probe";
    static constexpr const char* profile_clock = "none";
    static void run(backend_type& /*unused*/, frame_type& frame, const Plan<component_type>& plan,
                    const units::UnitSystem& units, BigInt steps)
    {
        frame.style = units.style;
        EXPECT_EQ(plan.slots[slot_of(evaluate::Phase::evaluate)].ops.size(), 1u);
        frame.steps += steps;
    }
};
} // namespace ATV

namespace
{

struct ProbeDriver : ATV::Driver<ATV::evaluate::Phase, ProbeDevice>
{
    using ATV::Driver<ATV::evaluate::Phase, ProbeDevice>::run_plan_;
};

// ── CPU vehicles ──────────────────────────────────────────────────────────

/// Counts builds, launches and destructions of one owned / borrowed probe.
struct ProbeState
{
    int builds = 0;
    int launches = 0;
    int destroys = 0;
};

class LifetimeProbe final : public ATV::cpu::Potential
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
    [[nodiscard]] ATV::Role role() const override { return 0; }
    [[nodiscard]] std::vector<ATV::DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::evaluate::Phase::evaluate, 0)};
    }
    void build(const ATV::cpu::BuildContext& /*ctx*/) override { ++state_->builds; }
    void launch(const ATV::cpu::LaunchContext& /*ctx*/) override { ++state_->launches; }

  private:
    std::shared_ptr<ProbeState> state_;
};

/// Component that runs an optional action at launch.
class LifecycleProbe : public ATV::cpu::Component
{
  public:
    explicit LifecycleProbe(std::string label) : label_(std::move(label)) {}
    [[nodiscard]] std::string name() const override { return label_; }
    void build(const ATV::cpu::BuildContext& /*ctx*/) override { ++builds; }
    void launch(const ATV::cpu::LaunchContext& /*ctx*/) override
    {
        ++launches;
        if (action)
            action();
    }
    void destroy(const ATV::cpu::DestroyContext& /*ctx*/) override { ++destroys; }
    [[nodiscard]] int frequency() const override { return cadence; }
    std::function<void()> action;
    int builds = 0, launches = 0, destroys = 0, cadence = 0;

    std::string label_;
};

/// Sampling-phase driver that exposes the live-run hooks.
// NOLINTNEXTLINE(bugprone-exception-escape): the move constructor of the driver may throw
class LiveLoop : public ATV::cpu::Driver<ATV::sampling::Phase>
{
  public:
    void validate_components() const override {}
    using Driver::begin_run_;
    using Driver::flush_live_;
    ATV::cpu::Runtime& runtime() { return *this->backend_; }
};

/// Minimal loop over md::Phase — the PARENT.
class OuterLoop : public ATV::cpu::Driver<ATV::md::Phase>
{
  public:
    // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method): the entry point of this loop; the base one is protected
    int run(ATV::cpu::Frame& frame, int budget)
    {
        setup_pass(frame);
        int iters = 0;
        for (int s = 0; s < budget; ++s)
        {
            mutable_outer_status().reset();
            step_once(s);
            ++iters;
            if (poll_criteria_(s) != ATV::Verdict::Continue)
                break;
        }
        teardown_pass();
        return iters;
    }

  protected:
    void validate_components() const override {}
};

/// Minimal loop over minimizer::Phase — the CHILD (different enum).
class InnerLoop : public ATV::cpu::Driver<ATV::minimizer::Phase>
{
  public:
    int default_budget() const override { return 10; }

  protected:
    void validate_components() const override {}
};

/// Counts build/launch/destroy; reports zero force after `at` calls.
class ConvergeAt : public ATV::cpu::Component
{
  public:
    explicit ConvergeAt(int at) : at_(at) {}
    [[nodiscard]] std::string name() const override { return "converge_at"; }
    void build(const ATV::cpu::BuildContext& /*ctx*/) override { ++builds; }
    void destroy(const ATV::cpu::DestroyContext& /*ctx*/) override { ++destroys; }
    void launch(const ATV::cpu::LaunchContext& ctx) override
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

ATV::cpu::Frame two_atoms()
{
    ATV::cpu::Frame f(2);
    for (int i = 0; i < 2; ++i)
    {
        f.span(ATV::kAtom_x)[i] = 0.5 * i;
        f.span(ATV::kAtom_y)[i] = 0.0;
        f.span(ATV::kAtom_z)[i] = 0.0;
        f.span(ATV::kAtom_mass)[i] = 1.0;
        f.span(ATV::kAtom_atomic_number)[i] = 1;
    }
    f.box = ATV::cpu::Box::cubic(10.0);
    return f;
}

using ATV::cpu::Evaluate;

} // namespace

// ── Driver ────────────────────────────────────────────────────────────────

TEST(Driver, RunPlanDelegatesFrameAndStepCountToBackendTraits)
{
    ProbeDriver driver;
    driver.on(ATV::evaluate::Phase::evaluate).add(ProbeComponent{});
    driver.build();
    ProbeFrame frame;
    driver.run_plan_(frame, 3);
    EXPECT_EQ(frame.steps, 3);
}

TEST(Driver, EnableProfilingForwardsLevelToBackend)
{
    ProbeDriver driver;
    driver.on(ATV::evaluate::Phase::evaluate).add(ProbeComponent{});
    driver.build();
    driver.enable_profiling(ATV::ProfileLevel::scopes);
    EXPECT_EQ(driver.profile().level(), ATV::ProfileLevel::scopes);
    EXPECT_EQ(driver.profile().backend(), "probe");
}

TEST(Driver, ProfileIsEmptyWithoutBackend)
{
    const ProbeDriver driver;
    EXPECT_EQ(driver.profile().size(), 0u);
    EXPECT_EQ(driver.profile().level(), ATV::ProfileLevel::off);
}

TEST(Driver, SetUnitsSelectsNamedStyleAndRejectsUnknownOne)
{
    ProbeDriver driver;
    EXPECT_EQ(driver.units().style, ATV::units::Style::lj); // LAMMPS default
    EXPECT_THROW(driver.set_units("kcal"), std::invalid_argument);
    driver.set_units("real");
    EXPECT_STREQ(driver.units().name(), "real");
    EXPECT_NEAR(driver.units().coulomb_constant(), 332.06371330062672, 1e-10);
}

TEST(Driver, RunPlanPublishesChosenUnitsStyleToBackend)
{
    ProbeDriver driver;
    driver.set_units("real");
    driver.on(ATV::evaluate::Phase::evaluate).add(ProbeComponent{});
    driver.build();
    ProbeFrame frame;
    driver.run_plan_(frame, 1);
    EXPECT_EQ(frame.style, ATV::units::Style::real);
}

TEST(Driver, SetCaptureBufferBytesRejectsZeroAndKeepsDefault)
{
    // A 0 budget is refused by the driver knob itself.
    ProbeDriver driver;
    EXPECT_THROW(driver.set_capture_buffer_bytes(0), std::invalid_argument);
    EXPECT_EQ(driver.capture_buffer_bytes(), ATV::kCaptureBufferBytes);
}

TEST(Driver, MoveConstructorRejectsBoundDriverAndLeavesSourceRunnable)
{
    ATV::cpu::Frame frame(1);
    LifecycleProbe probe("move_probe");
    LiveLoop loop;
    loop.on(ATV::sampling::Phase::energy).add_ref(probe);
    loop.build();
    loop.begin_run_(frame);
    EXPECT_THROW((LiveLoop(std::move(loop))), std::logic_error);
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move): the refused move left it untouched
    EXPECT_NO_THROW(loop.runtime().step_stage(ATV::slot_of(ATV::sampling::Phase::energy), 0));
    EXPECT_EQ(probe.launches, 1);
    loop.flush_live_();
}

// ── PhaseBuilder ──────────────────────────────────────────────────────────

TEST(PhaseBuilder, AddRefBorrowsComponentWithoutDestroyingIt)
{
    auto state = std::make_shared<ProbeState>();
    LifetimeProbe probe(state);
    {
        Evaluate eval;
        eval.on(ATV::evaluate::Phase::evaluate).add_ref(probe);
        eval.build();
        ATV::cpu::Frame frame(1);
        eval.run(frame);
        EXPECT_EQ(state->launches, 1);
    }
    EXPECT_EQ(state->destroys, 0);
}

TEST(PhaseBuilder, AddOwnsRvalueComponentUntilDriverIsDestroyed)
{
    auto state = std::make_shared<ProbeState>();
    {
        Evaluate eval;
        eval.on(ATV::evaluate::Phase::evaluate).add(LifetimeProbe{state});
        eval.build();
        ATV::cpu::Frame frame(1);
        eval.run(frame);
        EXPECT_EQ(state->launches, 1);
        EXPECT_EQ(state->destroys, 0);
    }
    EXPECT_EQ(state->destroys, 1);
}

TEST(PhaseBuilder, AddTakesOwnershipOfUniquePointer)
{
    auto state = std::make_shared<ProbeState>();
    {
        Evaluate eval;
        eval.on(ATV::evaluate::Phase::evaluate).add(std::make_unique<LifetimeProbe>(state));
        eval.build();
        ATV::cpu::Frame frame(1);
        eval.run(frame);
        EXPECT_EQ(state->launches, 1);
        EXPECT_EQ(state->destroys, 0);
    }
    EXPECT_EQ(state->destroys, 1);
}

TEST(PhaseBuilder, AddRejectsNullUniquePointer)
{
    Evaluate eval;
    std::unique_ptr<LifetimeProbe> null_probe;
    EXPECT_THROW(eval.on(ATV::evaluate::Phase::evaluate).add(std::move(null_probe)), std::invalid_argument);
}

TEST(PhaseBuilder, AddRefRejectsMutationOfCachedBuilderDuringDispatch)
{
    using P = ATV::sampling::Phase;
    ATV::cpu::Frame frame(1);
    LifecycleProbe mutator("mutator");
    LifecycleProbe added("added");
    LiveLoop child;
    LiveLoop parent;
    auto cached = child.on(P::energy);
    cached.add_ref(mutator);
    mutator.action = [&] { cached.add_ref(added); };
    parent.on(P::energy).add_ref(child, 0, 1);
    parent.build();
    parent.begin_run_(frame);
    EXPECT_THROW(parent.runtime().step_stage(ATV::slot_of(P::energy), 0), std::logic_error);
    EXPECT_FALSE(child.is_mounted({&added}));
    EXPECT_NO_THROW(cached.add_ref(added));
    parent.begin_run_(frame);
    EXPECT_EQ(added.builds, 1);
    parent.flush_live_();
}

TEST(PhaseBuilder, AddRefUsesNodeDefaultBudgetWhenUnspecified)
{
    ATV::cpu::Frame frame = two_atoms();
    InnerLoop inner; // default_budget() == 10
    ConvergeAt inner_comp{/*at=*/999};
    inner.on(ATV::minimizer::Phase::convergence_check).add_ref(inner_comp);
    OuterLoop outer;
    // budget = -1 → child.default_budget() == 10
    outer.on(ATV::md::Phase::end_of_step).add_ref(inner);
    outer.build();
    outer.run(frame, /*budget=*/2);
    // 2 outer × 10 inner default budget
    EXPECT_EQ(inner_comp.calls, 20);
}
