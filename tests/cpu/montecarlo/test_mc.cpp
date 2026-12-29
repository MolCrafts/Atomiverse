/// @file tests/cpu/montecarlo/test_mc.cpp
/// @brief Unit tests of the `cpu::mc::MC` preset (cpu/montecarlo/mc.h): the
///        constructor's temperature guard, `set_mover`, the build-time
///        validation of `validate_components` / `install_defaults` (mover,
///        energy source, nested HF node, neighbor list, row-order veto), the
///        compiled default Plan, the per-phase forces request, and the
///        decision / observation boundary of `run` and `run_nested_erased`
///        driven by mocks (no force field, no stochastic oracle).

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/plan.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/component/mover.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/driver/driver_node.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/transaction.h"
#include "atomiverse/cpu/montecarlo/translate_move.h"
#include "atomiverse/cpu/montecarlo/transmutation_move.h"
#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/montecarlo/move_selector.h"
#include "atomiverse/cpu/montecarlo/rigid_moves.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#endif

#include "cpu/driver/driver_test_helpers.h"

using namespace ATV;

namespace
{

/// @brief Minimal Mover-kind stub (no proposal logic) for validation tests.
struct StubMover : cpu::Mover
{
    [[nodiscard]] std::string name() const override { return "stub_mover"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
};

/// @brief Minimal Potential-kind energy stub for validation tests.
struct StubEnergy : cpu::Potential
{
    [[nodiscard]] std::string name() const override { return "stub_energy"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
};

/// @brief The exact shape a Gaussian method presents to an outer driver:
///        `Driver<scf::Phase>` (hence a `cpu::DriverNode`) + the pure `HF`
///        kind tag, and **not** a `Component`.
///
/// `cpu::scf::RHF` is this plus physics (`MeanFieldMethod` derives the same two
/// bases). The three `DriverNode` lifecycle ops — `build_on`,
/// `run_nested_erased`, `destroy_on` — are already implemented by
/// `cpu::Driver<PhaseEnum>`, so the only pure virtual left to satisfy is
/// `validate_components()`: a bare loop requires nothing. No physics, no
/// stages, no frame — this test is about *recognition*, and a stub keeps the
/// case out of `ATV_BUILD_HF` and in the milliseconds.
struct StubHfNode : cpu::Driver<ATV::scf::Phase>, cpu::HF
{
    void validate_components() const override {}
};

/// @brief A nested loop node that is NOT an energy source: same
///        `Driver<scf::Phase>` node shape, **no** `HF` tag.
///
/// The node-aware walk must count the `HF` kind, not "any nested driver".
struct StubBareNode : cpu::Driver<ATV::scf::Phase>
{
    void validate_components() const override {}
};

/// A plain `cpu::Component` on purpose: it must not double as an energy source
/// for `validate_components()`, so each test supplies its own explicit source
/// and the probe only ever observes.
class ForcesFlagProbe final : public cpu::Component
{
  public:
    explicit ForcesFlagProbe(std::string tag) : tag_(std::move(tag)) {}

    [[nodiscard]] std::string name() const override { return tag_; }

    void launch(const cpu::LaunchContext& ctx) override
    {
        if (ctx.forces_requested)
        {
            ++true_launches_;
        }
        else
        {
            ++false_launches_;
        }
    }

    [[nodiscard]] int launches() const { return true_launches_ + false_launches_; }
    [[nodiscard]] int true_launches() const { return true_launches_; }   ///< Launches that requested forces.
    [[nodiscard]] int false_launches() const { return false_launches_; } ///< Launches that were energy-only.

  private:
    std::string tag_;
    int true_launches_ = 0;
    int false_launches_ = 0;
};

/// @brief Component-name sequence of one compiled Plan phase slot.
std::vector<std::string> slot_names(const ATV::Plan<ATV::cpu::Component>& plan, std::size_t phase)
{
    std::vector<std::string> names;
    for (const auto& op : plan.slots[phase].ops)
        names.push_back(op.component->name());
    return names;
}

struct TrialMover : cpu::Mover
{
    bool clear_index = false;
    [[nodiscard]] bool requires_tag_index() const override { return clear_index; }
    [[nodiscard]] std::string name() const override { return "trial_mover_probe"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        auto& tx = *ctx.runtime.mc.proposal;
        tx.begin(cpu::mc::Transaction::Verb::Displace, ctx.frame);
        tx.set_log_proposal_ratio(0.0);
        tx.record_touch(ctx.frame, 0);
        ctx.frame.span(kAtom_x)[0] = 1.0;
        if (clear_index)
            ctx.frame.clear_tag_index();
    }
};
struct TrialEnergy : cpu::Potential
{
    bool fail = false;
    int calls = 0;
    [[nodiscard]] std::string name() const override { return "trial_energy_probe"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        EXPECT_TRUE(ctx.runtime.exec.trial_evaluation);
        EXPECT_FALSE(ctx.forces_requested);
        EXPECT_FALSE(ctx.stress_requested);
        ++calls;
        if (fail)
            throw std::runtime_error("trial evaluator failed");
        const double energy = 100.0 * ctx.frame.span(kAtom_x)[0];
        ctx.frame.meta.get(kEnergy) += energy;
        ctx.frame.meta.get(kEnergyPair) = energy;
        ctx.frame.span(kAtom_charge)[0] = energy;
    }
};
struct TrialObserver : cpu::Component
{
    int calls = 0;
    [[nodiscard]] std::string name() const override { return "trial_observer_probe"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        EXPECT_FALSE(ctx.runtime.exec.trial_evaluation);
        EXPECT_DOUBLE_EQ(ctx.frame.span(kAtom_x)[0], 0.0);
        EXPECT_DOUBLE_EQ(ctx.frame.meta.get(kEnergy), 0.0);
        EXPECT_DOUBLE_EQ(ctx.frame.meta.get(kEnergyPair), 0.0);
        EXPECT_DOUBLE_EQ(ctx.frame.span(kAtom_charge)[0], 0.0);
        ++calls;
    }
};
#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
constexpr double kEps = 0.0104, kSigma = 3.4, kCut = 8.0;

struct PatchProbe : cpu::mc::MC
{
    using MC::transaction_;
};

/// Spatially SCRAMBLED lattice: consecutive rows are far apart, so a spatial
/// sort has something to do and will visibly permute the tag column.
cpu::Frame scrambled_box(int side, double spacing)
{
    const int n = side * side * side;
    cpu::Frame f(n);
    int row = 0;
    for (int k = 0; k < side; ++k)
    {
        for (int j = 0; j < side; ++j)
        {
            for (int i = 0; i < side; ++i)
            {
                // Interleave the two halves of the z stack.
                const int kk = (k % 2 == 0) ? k / 2 : side - 1 - k / 2;
                f.span(kAtom_x)[row] = (i + 0.5) * spacing;
                f.span(kAtom_y)[row] = (j + 0.5) * spacing;
                f.span(kAtom_z)[row] = (kk + 0.5) * spacing;
                f.span(kAtom_mass)[row] = 39.948;
                f.span(kAtom_type)[row] = 1;
                f.span(kAtom_tag)[row] = row + 1;
                ++row;
            }
        }
    }
    f.box = cpu::Box::cubic(side * spacing);
    f.rebuild_tag_index(0, n);
    return f;
}

std::vector<TagInt> tag_column(const cpu::Frame& f)
{
    std::vector<TagInt> t(static_cast<std::size_t>(f.nlocal()));
    for (int i = 0; i < f.nlocal(); ++i)
        t[static_cast<std::size_t>(i)] = f.span(kAtom_tag)[i];
    return t;
}

#endif // ATV_HAS_POTENTIALS && ATV_HAS_NEIGHBOR

} // namespace

/// The temperature guard lives in `cpu::Metropolis`'s constructor;
/// `cpu::mc::MC` forwards to it, so constructing the preset with T <= 0 throws.
TEST(MC, ConstructorRejectsNonPositiveTemperature)
{
    EXPECT_THROW((cpu::mc::MC{0.0, 1u}), std::invalid_argument);
    EXPECT_THROW((cpu::mc::MC{-300.0, 1u}), std::invalid_argument);
}

TEST(MC, SetMoverAcceptsSameClassAgain)
{
    cpu::mc::MC mc{300.0, 1u};
    mc.set_mover(cpu::mc::TranslateMove{0.2});
    // Singular-by-name: re-setting the same Mover class is a no-op.
    EXPECT_NO_THROW(mc.set_mover(cpu::mc::TranslateMove{0.5}));
}

// `validate_components()` is protected on the preset, and it is `build()` that calls it
// — so these drive the gate through the public entry point rather than reaching past it.

TEST(MC, BuildRejectsMissingMover)
{
    cpu::mc::MC d{/*temperature_K=*/300.0, /*seed=*/12345u};
    d.on(sampling::Phase::energy).add(StubEnergy{});
    EXPECT_THROW(d.build(), std::runtime_error);
}

TEST(MC, BuildRejectsMissingEnergySource)
{
    // The MC ctor auto-adds ZeroEnergy at `energy` @ -999; it is not a
    // Potential kind, so it must NOT satisfy the energy-source requirement.
    cpu::mc::MC d{/*temperature_K=*/300.0, /*seed=*/12345u};
    d.on(sampling::Phase::propose).add(StubMover{});
    EXPECT_THROW(d.build(), std::runtime_error);
}

/// A nested HF node IS the energy source: `build()` must accept it without a
/// Potential / Bias / Semiempirical / GPW component.
TEST(MC, BuildAcceptsNestedHfNodeAsEnergySource)
{
    StubHfNode method;
    cpu::mc::MC d{/*temperature_K=*/300.0, /*seed=*/1u};
    d.on(sampling::Phase::propose).add(StubMover{});
    // NOTE: `add`/`add_ref`'s second positional argument is `order`, the third
    // is the nested budget — not `add(node, budget)`.
    d.on(sampling::Phase::energy).add_ref(method, /*order=*/0, /*budget=*/0); // the ONLY energy source
    EXPECT_NO_THROW(d.build());
}

/// A nested node that does not carry the `HF` tag is not an energy source.
TEST(MC, BuildRejectsNestedNodeWithoutHfTag)
{
    StubBareNode not_a_method;
    cpu::mc::MC d{/*temperature_K=*/300.0, /*seed=*/1u};
    d.on(sampling::Phase::propose).add(StubMover{});
    d.on(sampling::Phase::energy)
        .add_ref(not_a_method, /*order=*/0,
                 /*budget=*/0);
    EXPECT_THROW(d.build(), std::runtime_error);
}

/// Mover + energy source is a complete preset: `build()` succeeds and compiles
/// the default Plan (driver-owned zeroing ahead of the energy source).
TEST(MC, BuildCompilesDefaultPlanShape)
{
    ATV::cpu::mc::MC mc{300.0, 12345u};
    mc.set_mover(ATV::cpu::mc::TranslateMove{0.2});
    atv_test::StubEnergyEvaluator energy;
    mc.on(ATV::sampling::Phase::energy).add_ref(energy);
    mc.build();

    const auto& plan = mc.plan();
    ASSERT_EQ(plan.slots.size(), static_cast<std::size_t>(ATV::sampling::Phase::COUNT));
    using P = ATV::sampling::Phase;
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::propose)), (std::vector<std::string>{"translate"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::energy)),
              (std::vector<std::string>{"zero_forces", "zero_energy", "stub_energy"}));
    EXPECT_TRUE(slot_names(plan, static_cast<std::size_t>(P::end_of_step)).empty());
}

TEST(MC, SetSemigrandRejectsBuiltDisplacementPlanBeforeFirstRun)
{
    cpu::mc::MC mc{300.0, 7u};
    mc.set_mover(cpu::mc::TranslateMove{0.2});
    mc.on(sampling::Phase::energy).add(StubEnergy{});
    mc.build();
    EXPECT_THROW(mc.set_semigrand(300.0, 0.), std::invalid_argument);
    EXPECT_NO_THROW(mc.build());
}

TEST(MC, PhaseWantsForcesVetoesEnergyPhase)
{
    cpu::Frame frame = atv_test::make_trivial_frame(2);

    ForcesFlagProbe probe{"probe_mc_energy"};
    cpu::mc::MC d{/*temperature_K=*/300.0, /*seed=*/12345u};
    d.on(sampling::Phase::propose).add(StubMover{}, /*order=*/0);
    d.on(sampling::Phase::energy).add(StubEnergy{}, /*order=*/0);
    d.on(sampling::Phase::energy).add_ref(probe, /*order=*/10);
    d.build();
    d.run(frame, /*budget=*/1);

    // Bootstrap pass (step kBootstrapStep) + one sweep — the slot ran.
    ASSERT_GE(probe.launches(), 2);
    EXPECT_EQ(probe.true_launches(), 0) << "MC's energy phase requested forces on " << probe.true_launches() << " of "
                                        << probe.launches()
                                        << " launches — the trial energy pipeline is still paying for "
                                           "gradients the Metropolis test throws away";
    EXPECT_EQ(probe.false_launches(), probe.launches());
}

TEST(MC, PhaseWantsForcesKeepsProposeAndEndOfStep)
{
    cpu::Frame frame = atv_test::make_trivial_frame(2);

    ForcesFlagProbe propose_probe{"probe_mc_propose"};
    ForcesFlagProbe end_probe{"probe_mc_end_of_step"};
    cpu::mc::MC d{/*temperature_K=*/300.0, /*seed=*/12345u};
    d.on(sampling::Phase::propose).add(StubMover{}, /*order=*/0);
    d.on(sampling::Phase::propose).add_ref(propose_probe, /*order=*/10);
    d.on(sampling::Phase::energy).add(StubEnergy{}, /*order=*/0);
    d.on(sampling::Phase::end_of_step).add_ref(end_probe, /*order=*/10);
    d.build();
    d.run(frame, /*budget=*/1);

    ASSERT_GT(propose_probe.launches(), 0);
    ASSERT_GT(end_probe.launches(), 0);
    EXPECT_EQ(propose_probe.false_launches(), 0) << "the energy-only veto leaked out of the energy slot into `propose`";
    EXPECT_EQ(end_probe.false_launches(), 0) << "the energy-only veto leaked out of the energy slot into "
                                                "`end_of_step` — a slot flag was applied per driver";
}

// Orchestration unit: mocks exercise MC::run's decision/observation boundary,
// with no force field, neighbor build, physical trajectory or stochastic oracle.
TEST(MC, RunRestoresRejectedTrialOutputsBeforeObservation)
{
    for (int indexed : {0, 1, 2})
    {
        cpu::Frame frame(2);
        frame.span(kAtom_tag)[0] = 19;
        frame.rebuild_tag_index(0, indexed);
        const auto expected = frame.meta.get(cpu::kTagIndex);
        frame.box = cpu::Box::cubic(10);
        TrialMover mover;
        mover.clear_index = indexed != 0;
        TrialEnergy energy;
        TrialObserver observer;
        cpu::mc::MC mc(1.0, 1);
        mc.on(sampling::Phase::propose).add_ref(mover);
        mc.set_evaluator_ref(energy);
        mc.on(sampling::Phase::end_of_step).add_ref(observer);
        mc.build();
        mc.run(frame, 1);             // uphill 100 eV at 1 K is deterministically rejected
        EXPECT_EQ(observer.calls, 1); // bootstrap was energy-only
        EXPECT_EQ(energy.calls,
                  3); // bootstrap, proposal, restored configuration
        EXPECT_EQ(mc.accepts(), 0);
        EXPECT_EQ(frame.meta.get(cpu::kTagIndex), expected);
    }
}

TEST(MC, RunRetriesFailedBootstrapWithoutObservingIt)
{
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    TrialMover mover;
    TrialEnergy energy;
    TrialObserver observer;
    cpu::mc::MC mc(1.0, 1);
    mc.on(sampling::Phase::propose).add_ref(mover);
    mc.set_evaluator_ref(energy);
    mc.on(sampling::Phase::end_of_step).add_ref(observer);
    mc.build();
    energy.fail = true;
    EXPECT_THROW(mc.run(frame, 0), std::runtime_error);
    energy.fail = false;
    mc.run(frame, 0);
    EXPECT_EQ(energy.calls, 2);
    EXPECT_EQ(observer.calls, 0);
}

TEST(MC, RunNestedErasedKeepsDecisionBoundaryAndRestoresParentServices)
{
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    TrialMover mover;
    TrialEnergy energy;
    TrialObserver observer;
    cpu::mc::MC mc(1.0, 1);
    mc.on(sampling::Phase::propose).add_ref(mover);
    mc.set_evaluator_ref(energy);
    mc.on(sampling::Phase::end_of_step).add_ref(observer);
    Plan<cpu::Component> outer;
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(outer);
    runtime.set_frame(frame);
    runtime.build_components();
    mc.build_on(runtime);
    const auto saved = runtime.context().loop;
    EXPECT_EQ(mc.run_nested_erased(runtime.context(), frame, 1), 1);
    EXPECT_EQ(observer.calls, 1);
    EXPECT_EQ(energy.calls, 3);
    EXPECT_EQ(mc.accepts(), 0);
    EXPECT_EQ(runtime.context().mc.proposal, nullptr);
    EXPECT_EQ(runtime.context().loop.status, saved.status);
    EXPECT_EQ(runtime.context().loop.metrics, saved.metrics);
    mc.destroy_on(runtime);
    runtime.destroy_components();
}

#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
TEST(MC, SetNvtRejectsBuiltTransmutationPlanBeforeFirstRun)
{
    cpu::mc::MC mc{7u};
    mc.set_semigrand(1., 0.);
    mc.set_mover(cpu::mc::TransmutationMove{0, 1});
    mc.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
    mc.set_evaluator(cpu::PairLJCut{1., 1., 2.5});
    mc.build();
    EXPECT_THROW(mc.set_nvt(1.), std::invalid_argument);
    EXPECT_NO_THROW(mc.set_semigrand(1., 0.25));
    EXPECT_TRUE(mc.plan().slots[slot_of(sampling::Phase::energy)].forces_requested);
}

TEST(MC, PrepareSamplingReservesTransmutationPatchAfterPeriodicGhostGrowth)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(8.);
    frame.span(kAtom_x)[0] = 0.25;
    frame.span(kAtom_x)[1] = 7.;
    frame.span(kAtom_mass)[0] = frame.span(kAtom_mass)[1] = 1.;
    frame.span(kAtom_type)[0] = 0;
    frame.span(kAtom_type)[1] = 1;
    const int capacity = frame.capacity();
    PatchProbe mc;
    mc.set_units("lj");
    mc.set_semigrand(1., 0.);
    mc.set_mover(cpu::mc::TransmutationMove{0, 1});
    mc.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
    mc.set_evaluator(cpu::PairLJCut{1., 1., 2.5});
    mc.build();
    mc.run(frame, 0);
    ASSERT_GT(frame.capacity(), capacity);
    const auto& patch = mc.transaction_().patch();
    ASSERT_GE(patch.capacity(), 1);
    const auto* storage = patch.span(kAtom_type).data();
    mc.run(frame, 1);
    EXPECT_EQ(patch.span(kAtom_type).data(), storage);
}

TEST(MC, PrepareSamplingPreservesRigidPatchAfterPeriodicGhostGrowth)
{
    const auto check = [](auto mover) {
        SCOPED_TRACE(mover.name());
        cpu::Frame frame(2);
        frame.box = cpu::Box::cubic(8.);
        frame.span(kAtom_x)[0] = 0.25;
        frame.span(kAtom_x)[1] = 7.;
        for (int i = 0; i < 2; ++i)
        {
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_type)[i] = 0;
            frame.span(kAtom_mass)[i] = 1.;
        }
        frame.rebuild_tag_index(0, 2);
        frame.add_bond(1, 2, 0);
        const int capacity = frame.capacity();
        PatchProbe mc;
        mc.set_units("lj");
        mc.set_nvt(1.);
        mc.set_mover(std::move(mover));
        mc.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
        mc.set_evaluator(cpu::PairLJCut{1., 1., 2.5});
        mc.build();
        mc.run(frame, 0);
        ASSERT_GT(frame.capacity(), capacity);
        const auto& patch = mc.transaction_().patch();
        ASSERT_GE(patch.capacity(), 2);
        const auto* storage = patch.span(kAtom_x).data();
        ASSERT_EQ(mc.run(frame, 1), 1);
        EXPECT_EQ(mc.transaction_().size(), 2U);
        EXPECT_EQ(patch.span(kAtom_x).data(), storage);
    };
    check(cpu::mc::RigidTranslateMove{0.1});
    check(cpu::mc::RigidRotateMove{0.2});
    check(cpu::mc::MoveSelector{}.add(cpu::mc::RigidTranslateMove{0.1}, 1).add(cpu::mc::RigidRotateMove{0.2}, 1));
}

TEST(MC, AdvanceStepPreservesRigidPatchDuringLaunchAfterTrialGhostGrowth)
{
    class BeforeMove final : public cpu::Component
    {
      public:
        [[nodiscard]] const StorageReal* storage() const { return storage_; }
        [[nodiscard]] std::string name() const override { return "before_move"; }
        void launch(const cpu::LaunchContext& ctx) override
        {
            if (ctx.step != 1)
                return;
            EXPECT_GT(ctx.frame.nghost(), 0);
            EXPECT_GT(ctx.frame.capacity(), ctx.frame.nlocal());
            storage_ = ctx.runtime.mc.proposal->patch().span(kAtom_x).data();
        }

      private:
        const StorageReal* storage_ = nullptr;
    };

    const auto check = [](auto mover) {
        SCOPED_TRACE(mover.name());
        auto frame = atv_test::make_trivial_frame(2);
        frame.box = cpu::Box::cubic(8.);
        // Start 0.01 beyond the 2.5 + 0.3 ghost layer. The first trial creates periodic ghosts.
        frame.span(kAtom_x)[0] = frame.span(kAtom_x)[1] = 2.81;
        frame.span(kAtom_y)[0] = 3.5;
        frame.span(kAtom_y)[1] = 4.5;
        frame.span(kAtom_z)[0] = frame.span(kAtom_z)[1] = 4.;
        frame.rebuild_tag_index(0, 2);
        frame.add_bond(1, 2, 0);
        const int capacity = frame.capacity();
        BeforeMove before;
        PatchProbe mc;
        mc.set_units("lj");
        mc.set_nvt(1.);
        mc.on(sampling::Phase::propose).add_ref(before, -1);
        mc.set_mover(std::move(mover));
        mc.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
        mc.set_evaluator(cpu::PairLJCut{1., 1., 2.5});
        mc.build();
        mc.run(frame, 0);
        ASSERT_EQ(frame.nghost(), 0);
        ASSERT_EQ(frame.capacity(), capacity);
        ASSERT_EQ(mc.run(frame, 2), 2);
        ASSERT_NE(before.storage(), nullptr);
        EXPECT_EQ(mc.transaction_().size(), 2U);
        EXPECT_EQ(mc.transaction_().patch().span(kAtom_x).data(), before.storage());
    };
    check(cpu::mc::RigidTranslateMove{1.});
    check(cpu::mc::RigidRotateMove{3.});
    check(cpu::mc::MoveSelector{}.add(cpu::mc::RigidTranslateMove{1.}, 1).add(cpu::mc::RigidRotateMove{3.}, 1));
}

TEST(MC, BuildRejectsPairWithoutNeighborList)
{
    cpu::mc::MC mc{300.0, 1u};
    mc.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCut});
    mc.set_mover(cpu::mc::TranslateMove{0.2});
    EXPECT_THROW(mc.build(), std::runtime_error);
}

/// `mc::Transaction` records a trial's changeset as frame ROWS, and the
/// neighbour rebuild that would spatially reorder those rows runs INSIDE the
/// trial; a reorder between `record_touch` and `rollback` would splice a
/// saved row over an unrelated atom. So the preset makes the request, at
/// `build()`, on the list it was handed — the user does not have to know.
/// The fully assembled preset (pair + neighbor list + mover) builds cleanly.
TEST(MC, BuildForbidsRowReorderingOnNeighborList)
{
    auto f = scrambled_box(4, 4.0);

    cpu::NeighborList<> nl{6.0, /*skin=*/1.0, /*every=*/1, /*delay=*/0,
                           /*check=*/false};
    nl.set_atom_sort(/*nfreq=*/1);

    cpu::mc::MC mc{/*T [K]=*/300.0, /*seed=*/7u};
    mc.set_evaluator(cpu::PairLJCut{0.0104, 3.4, 6.0});
    mc.set_neighbor_ref(nl);
    mc.set_mover(cpu::mc::TranslateMove{0.2});
    mc.build();

    const auto before = tag_column(f);
    cpu::Context ctx;
    nl.activate(ctx);
    ASSERT_NE(ctx.md.atom_sort, nullptr);
    EXPECT_FALSE(ctx.md.atom_sort->enabled());
    EXPECT_EQ(tag_column(f), before);
}
#endif // ATV_HAS_POTENTIALS && ATV_HAS_NEIGHBOR
