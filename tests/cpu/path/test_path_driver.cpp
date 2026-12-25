/// @file tests/cpu/path/test_path_driver.cpp
/// @brief Unit tests of `cpu::PathDriver` (cpu/path/path_driver.h): the Plan
///        `build()` compiles for a NEB band, the force-source recognition of
///        `validate_components()`, and the per-replica-pass zeroing of the
///        force / energy accumulators in `run()`.
///
/// `PathDriver::run()` replays `path::Phase::force` once per replica, per band
/// iteration, against that replica's own persistent Frame. With an
/// accumulating (`+=`) source — which is what every in-tree evaluator is — a
/// band held at fixed geometry must see the SAME force on every iteration.
///
/// `HF` is a pure polymorphic tag (`cpu/component/hf.h`), **not** a Component.
/// `on(phase).add` copies `provides_force` onto the slot, so a band whose
/// force source is a nested method is visible to `for_each_pending`. The
/// validation cases stop at `build()`: whether the recognised node then runs
/// per replica is `Runtime::run_slot_`'s business, not `validate_components`'.

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/component/optimizer.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/driver/driver_node.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/replica/replica_expansion.h"

#include "cpu/driver/driver_test_helpers.h"

namespace {

constexpr double kSpring = 1.5;  ///< Spring constant [eV/Angstrom^2].
constexpr double kCentre = -1.0; ///< Harmonic centre x0 [Angstrom]; off the
                                 ///< band so every image feels a nonzero force.
constexpr int kImages = 3;       ///< Band size (the expansion's minimum).
constexpr int kIterations = 2;   ///< Band iterations to run.

/// @brief Image x-coordinates produced by `LinearInterpolation` for a band from
///        x = 0 to x = 0.6 with three images [Angstrom].
constexpr double kImageX[kImages] = {0.0, 0.3, 0.6};

/// @brief 1-D harmonic stub written the way every real evaluator writes:
///        `+=` into the accumulator channels.
///
/// `F_x = -k (x - x0)`, no y/z contribution.
class AccumulatingHarmonicX : public ATV::cpu::Potential {
  public:
    /// @brief Construct with a spring constant and centre.
    /// @param k Spring constant [eV/Angstrom^2].
    /// @param x0 Harmonic centre [Angstrom].
    AccumulatingHarmonicX(double k, double x0) : k_(k), x0_(x0) {}

    std::string name() const override { return "accumulating_harmonic_x"; }

    void launch(const ATV::cpu::LaunchContext& ctx) override {
        auto& f = ctx.frame;
        const int n = f.nlocal();
        double e = 0.0;
        for (int i = 0; i < n; ++i) {
            const double dx = f.span(ATV::kAtom_x)[i] - x0_;
            e += 0.5 * k_ * dx * dx;
            f.span(ATV::kAtom_fx)[i] += -k_ * dx;
        }
        f.meta.get(ATV::kEnergy) += e;
    }

  private:
    double k_;  ///< Spring constant [eV/Angstrom^2].
    double x0_; ///< Harmonic centre [Angstrom].
};

/// @brief Records `fx` of atom 0 at the tail of every per-replica force pass.
///
/// One entry per `(iteration, replica)` pass, in execution order — the band's
/// force history as the driver actually produced it.
class ForceProbe : public ATV::cpu::Component {
  public:
    std::vector<double> fx; ///< Recorded `kAtom_fx[0]` [eV/Angstrom].

    std::string name() const override { return "force_probe"; }
    ATV::Role role() const override {
        return static_cast<ATV::Role>(ATV::RoleFlag::FrameImmutable);
    }
    void launch(const ATV::cpu::LaunchContext& ctx) override {
        fx.push_back(ctx.frame.span(ATV::kAtom_fx)[0]);
    }
};

/// @brief Band optimizer that moves nothing: it satisfies the `Optimizer`
///        requirement and keeps the band geometry bit-identical between
///        iterations, so any change in the measured force is the accumulator.
class FrozenOptimizer : public ATV::cpu::Optimizer {
  public:
    std::string name() const override { return "frozen_optimizer"; }
    void launch(const ATV::cpu::LaunchContext&) override {}
};

/// @brief The exact shape a Gaussian method presents to an outer driver:
///        `Driver<scf::Phase>` (hence a `cpu::DriverNode`) + the pure `HF` kind
///        tag, and **not** a `Component`.
///
/// `cpu::scf::RHF` is this plus physics. The `DriverNode` lifecycle ops are
/// implemented by `cpu::Driver<PhaseEnum>`, so the only pure virtual left is
/// `validate_components()`: a bare loop requires nothing. A stub keeps the
/// case off `ATV_BUILD_HF` and in the milliseconds.
struct StubHfNode : ATV::cpu::Driver<ATV::scf::Phase>, ATV::cpu::HF {
    void validate_components() const override {}
};

/// @brief A nested loop node that is NOT a force source: same
///        `Driver<scf::Phase>` node shape, **no** `HF` tag.
struct StubBareNode : ATV::cpu::Driver<ATV::scf::Phase> {
    void validate_components() const override {}
};

/// @brief Substring probe on a thrown validation message.
bool mentions(const std::runtime_error& e, const std::string& needle) {
    return std::string(e.what()).find(needle) != std::string::npos;
}

/// @brief One atom on the x-axis.
/// @param x Position along x [Angstrom].
/// @return A single-atom Frame in a box large enough never to bind.
ATV::cpu::Frame particle_at(double x) {
    ATV::cpu::Frame f(1);
    f.span(ATV::kAtom_x)[0] = x;
    f.span(ATV::kAtom_y)[0] = 0.0;
    f.span(ATV::kAtom_z)[0] = 0.0;
    f.span(ATV::kAtom_mass)[0] = 1.0;
    f.span(ATV::kAtom_type)[0] = 1;
    f.span(ATV::kAtom_tag)[0] = 1;
    f.box = ATV::cpu::Box::cubic(50.0);
    return f;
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

// ─── build() ────────────────────────────────────────────────────────────

TEST(PathDriver, BuildCompilesDefaultPlanShape) {
    ATV::cpu::PathDriver neb;
    atv_test::StubForceEvaluator force;
    neb.on(ATV::path::Phase::force).add_ref(force);
    neb.set_observer(ATV::cpu::path::NebCoupling{1.0});
    neb.set_observer(ATV::cpu::path::BandLBFGS{});
    neb.build();

    const auto& plan = neb.plan();
    ASSERT_EQ(plan.slots.size(),
              static_cast<std::size_t>(ATV::path::Phase::COUNT));
    using P = ATV::path::Phase;
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::couple)),
              (std::vector<std::string>{"neb_coupling"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::search_direction)),
              (std::vector<std::string>{"band_lbfgs"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::convergence_check)),
              (std::vector<std::string>{"band_lbfgs"}));
}

// ─── validate_components() ──────────────────────────────────────────────

/// A nested HF node IS the band's force source.
TEST(PathDriver, ValidateComponentsAcceptsNestedHfNodeAsForceSource) {
    FrozenOptimizer opt;
    StubHfNode method;

    ATV::cpu::PathDriver band;
    band.on(ATV::path::Phase::search_direction).add_ref(opt, /*order=*/0);
    // NOTE: `add`/`add_ref`'s second positional argument is `order`, the third
    // is the nested budget — not `add(node, budget)`.
    band.on(ATV::path::Phase::force)
        .add_ref(method, /*order=*/0, /*budget=*/0); // the ONLY force source

    EXPECT_NO_THROW(band.build());
}

/// With the HF node counted, the only thing left missing from an
/// optimizer-less band is the `Optimizer`: the reported requirement is a
/// direct read-out of whether the node was seen as the force source.
TEST(PathDriver, ValidateComponentsCreditsNestedHfNodeAsForceNotOptimizer) {
    StubHfNode method;

    ATV::cpu::PathDriver band;
    band.on(ATV::path::Phase::force).add_ref(method, /*order=*/0, /*budget=*/0);

    try {
        band.build();
        FAIL() << "expected throw — the band has no Optimizer";
    } catch (const std::runtime_error& e) {
        EXPECT_TRUE(mentions(e, "Optimizer"))
            << "the nested HF node was not credited as the force source: "
            << e.what();
    }
}

/// No source of any kind (neither component kind nor HF node) still throws.
TEST(PathDriver, ValidateComponentsRejectsBandWithoutForceSource) {
    FrozenOptimizer opt;

    ATV::cpu::PathDriver band;
    band.on(ATV::path::Phase::search_direction).add_ref(opt, /*order=*/0);

    try {
        band.build();
        FAIL() << "expected throw — the band has no force source";
    } catch (const std::runtime_error& e) {
        EXPECT_TRUE(mentions(e, "force source")) << e.what();
    }
}

/// A nested node WITHOUT the `HF` tag is not a force source either: pins the
/// check against a `dynamic_cast<const DriverNode*>`-shaped shortcut that
/// would count any nested loop.
TEST(PathDriver, ValidateComponentsRejectsNestedNodeWithoutHfTag) {
    FrozenOptimizer opt;
    StubBareNode not_a_method;

    ATV::cpu::PathDriver band;
    band.on(ATV::path::Phase::search_direction).add_ref(opt, /*order=*/0);
    band.on(ATV::path::Phase::force)
        .add_ref(not_a_method, /*order=*/0, /*budget=*/0);

    EXPECT_THROW(band.build(), std::runtime_error);
}

// ─── run() ──────────────────────────────────────────────────────────────

/// Two band iterations at frozen geometry must report identical replica
/// forces, equal to the single-pass analytic force; a ratio of 2 means the
/// driver never zeroed `kAtom_f*` before the per-replica force pass.
TEST(PathDriver, RunZeroesForcesBeforeEachReplicaPass) {
    ATV::cpu::Frame initial = particle_at(kImageX[0]);
    ATV::cpu::Frame product = particle_at(kImageX[kImages - 1]);
    ATV::cpu::LinearInterpolation expand{product, kImages};

    ForceProbe probe;
    ATV::cpu::PathDriver band;
    band.on(ATV::path::Phase::force)
        .add(AccumulatingHarmonicX{kSpring, kCentre}, /*order=*/0);
    band.on(ATV::path::Phase::force).add_ref(probe, /*order=*/1000);
    band.on(ATV::path::Phase::search_direction)
        .add(FrozenOptimizer{}, /*order=*/0);
    band.set_threads(1);
    band.enable_profiling(ATV::ProfileLevel::off);
    band.build();

    const int iters = band.run(initial, expand, kIterations);

    ASSERT_EQ(iters, kIterations)
        << "no criterion should have stopped an unconverged band";
    ASSERT_EQ(probe.fx.size(), static_cast<std::size_t>(kIterations * kImages));

    // The geometry never moved, so iteration 1's force IS iteration 0's force.
    for (int i = 0; i < kImages; ++i) {
        SCOPED_TRACE("replica " + std::to_string(i));
        EXPECT_NEAR(probe.fx[kImages + i], probe.fx[i], 1e-12)
            << "iteration 1 fx = " << probe.fx[kImages + i]
            << " vs iteration 0 fx = " << probe.fx[i]
            << "; a ratio of 2 means PathDriver never zeroed kAtom_f* before "
               "the per-replica force pass.";
    }

    // ... and that shared value is the single-pass analytic force, not a sum.
    for (int i = 0; i < kImages; ++i) {
        SCOPED_TRACE("replica " + std::to_string(i));
        const double f_ref = -kSpring * (kImageX[i] - kCentre);
        EXPECT_NEAR(probe.fx[i], f_ref, 1e-12);
        EXPECT_NEAR(probe.fx[kImages + i], f_ref, 1e-12);
    }
}
