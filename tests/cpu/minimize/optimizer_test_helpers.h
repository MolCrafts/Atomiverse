/// @file tests/cpu/minimize/optimizer_test_helpers.h
/// @brief Checks and harnesses shared by the per-class optimizer tests
///        (test_lbfgs.cpp, test_cg.cpp, test_fire.cpp,
///        test_joint_cell_relax.cpp).
///
/// Several optimizers implement the same contract in their own `launch()`:
/// a nonfinite force is rejected before anything changes, the first
/// measurement has no energy difference, a failed line search stops the loop
/// at the origin, and the accepted line-search trial's forces are left for
/// the driver to reuse. Each check is written once here and instantiated by
/// the test of every class that implements it.
#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/iteration_status.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/line_search.h"
#include "atomiverse/cpu/minimize/minimize.h"

namespace atv_test::minimize
{

// ── Contract checks on a bare optimizer component ─────────────────────────

inline void lock_y(ATV::cpu::Frame& frame)
{
    using namespace ATV;
    using cpu::minimizer::internal::axis_columns;
    frame.span(kAtom_tag)[0] = 41;
    frame.blocks.emplace("fixed_axes", cpu::Block(1));
    for (const auto& key : axis_columns)
        frame.block("fixed_axes").insert(key.key, {.dtype = key.dtype});
    frame.span(axis_columns[0])[0] = 41;
    frame.span(axis_columns[2])[0] = 1;
    frame.span(kAtom_y)[0] = -0.;
    frame.span(kAtom_fy)[0] = 1000;
}

template <class Optimizer>
void expect_axis_step(Optimizer& optimizer, double length, bool displacement)
{
    using namespace ATV;
    using cpu::minimizer::internal::axis_columns;
    cpu::Context ctx;
    ctx.units = units::from_style("lj");
    ConvergenceMetrics metrics;
    ctx.loop.metrics = &metrics;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    lock_y(f);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_fx)[0] = 3;
    f.span(kAtom_fz)[0] = 4;
    for (int all : {0, 1})
    {
        f.span(axis_columns[1])[0] = all;
        f.span(axis_columns[3])[0] = all;
        f.span(kAtom_x)[0] = f.span(kAtom_z)[0] = 0;
        optimizer.build({ctx, f});
        for (auto phase :
             {minimizer::Phase::search_direction, minimizer::Phase::line_search, minimizer::Phase::convergence_check})
            optimizer.launch({ctx, f, slot_of(phase), 0});
        // Project (3,1000,4) to (3,0,4) before measuring or clipping the step.
        const double step = all ? 0 : length;
        EXPECT_NEAR(f.span(kAtom_x)[0], 0.6 * step, 1e-8);
        EXPECT_NEAR(f.span(kAtom_z)[0], 0.8 * step, 1e-8);
        EXPECT_EQ(f.span(kAtom_y)[0], 0.);
        EXPECT_TRUE(std::signbit(f.span(kAtom_y)[0]));
        EXPECT_EQ(f.span(kAtom_fy)[0], 1000);
        EXPECT_EQ(metrics.max_force, all ? 0 : 5);
        EXPECT_DOUBLE_EQ(metrics.rms_force, all ? 0. : std::sqrt(12.5));
        EXPECT_EQ(metrics.has_displacement, displacement);
        if (displacement)
        {
            EXPECT_NEAR(metrics.max_displacement, 0.8 * step, 1e-8);
            EXPECT_NEAR(metrics.rms_displacement, step / std::sqrt(2.), 1e-8);
        }
        optimizer.destroy({ctx, f});
    }
}

template <class Optimizer>
void expect_axis_rollback(bool throws, bool unset)
{
    using namespace ATV;
    cpu::Context ctx;
    IterationStatus status;
    ctx.loop.status = &status;
    cpu::Frame f(1);
    lock_y(f);
    f.span(kAtom_fx)[0] = 1;
    if (unset)
    {
        f.block("atoms").mark_unset("image");
    }
    else
    {
        f.span(kAtom_image)[0] = 2;
    }
    f.meta.get(kStress)[1] = 4;
    f.meta.get(kEnergy) = f.meta.get(kEnergyBond) = 3;
    Optimizer optimizer;
    optimizer.build({ctx, f});
    int calls = 0;
    ctx.opt.reeval_forces = [&](bool) {
        ++calls;
        EXPECT_EQ(f.span(kAtom_y)[0], 0.);
        EXPECT_TRUE(std::signbit(f.span(kAtom_y)[0]));
        EXPECT_EQ(f.block("atoms").unset("image"), unset);
        EXPECT_EQ(std::as_const(f).span(kAtom_image)[0], unset ? 0 : 2);
        f.span(kAtom_image)[0] = 3;
        f.span(kAtom_fx)[0] = f.span(kAtom_fy)[0] = -8;
        f.meta.get(kEnergy) = f.meta.get(kEnergyBond) = 9;
        f.meta.get(kStress)[1] = 0;
        if (throws)
            throw std::runtime_error("trial failed");
    };
    optimizer.launch({ctx, f, slot_of(minimizer::Phase::search_direction), 0});
    auto search = [&] { optimizer.launch({ctx, f, slot_of(minimizer::Phase::line_search), 0}); };
    if (throws)
    {
        EXPECT_THROW(search(), std::runtime_error);
    }
    else
    {
        search();
        EXPECT_TRUE(status.stop_requested);
    }
    EXPECT_GT(calls, 0);
    EXPECT_TRUE(std::signbit(f.span(kAtom_y)[0]));
    EXPECT_EQ(f.span(kAtom_y)[0], 0.);
    EXPECT_EQ(f.span(kAtom_x)[0], 0.);
    EXPECT_EQ(f.block("atoms").unset("image"), unset);
    EXPECT_EQ(std::as_const(f).span(kAtom_image)[0], unset ? 0 : 2);
    EXPECT_EQ(f.span(kAtom_fx)[0], 1);
    EXPECT_EQ(f.span(kAtom_fy)[0], 1000);
    EXPECT_EQ(f.meta.get(kEnergy), 3);
    EXPECT_EQ(f.meta.get(kEnergyBond), 3);
    EXPECT_EQ(f.meta.get(kStress)[1], 4);
}

template <class Optimizer>
void expect_projected_step()
{
    using namespace ATV;
    Optimizer optimizer;
    cpu::Context ctx;
    ConvergenceMetrics metrics;
    ctx.loop.metrics = &metrics;
    cpu::Frame f(2);
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    // Rebuild the same optimizer across mixed, all-fixed and all-mobile masks.
    for (int bits : {1, 3, 0})
    {
        f.span(minimizer::kAtomFixed)[0] = bits & 1;
        f.span(minimizer::kAtomFixed)[1] = bits >> 1;
        f.span(kAtom_x)[0] = 2;
        f.span(kAtom_x)[1] = 1;
        f.span(kAtom_fx)[0] = 12;
        f.span(kAtom_fx)[1] = 3;
        optimizer.build({ctx, f});
        for (auto phase :
             {minimizer::Phase::search_direction, minimizer::Phase::line_search, minimizer::Phase::convergence_check})
            optimizer.launch({ctx, f, slot_of(phase), 0});
        EXPECT_EQ(f.span(kAtom_fx)[0], 12);
        if (bits)
        {
            EXPECT_EQ(f.span(kAtom_x)[0], 2);
        }
        else
        {
            EXPECT_GT(f.span(kAtom_x)[0], 2);
        }
        const double dx = f.span(kAtom_x)[1] - 1;
        if (bits == 3)
        {
            EXPECT_EQ(dx, 0);
        }
        else
        {
            EXPECT_GT(dx, 0);
        }
        EXPECT_EQ(metrics.max_force, bits == 3 ? 0 : bits ? 3 : 12);
        EXPECT_DOUBLE_EQ(metrics.rms_force, std::sqrt(bits == 3 ? 0. : bits ? 3. : 153. / 6));
        if (bits)
        {
            EXPECT_NEAR(metrics.rms_displacement, dx / std::sqrt(3.), 1e-14);
        }
        f.span(kAtom_fx)[0] = std::numeric_limits<double>::infinity();
        EXPECT_THROW(optimizer.launch({ctx, f, slot_of(minimizer::Phase::convergence_check), 0}), std::runtime_error);
        optimizer.destroy({ctx, f});
    }
}

template <class Optimizer>
void expect_fixed_rollback()
{
    using namespace ATV;
    Optimizer optimizer;
    cpu::Context ctx;
    IterationStatus status;
    ctx.loop.status = &status;
    cpu::Frame f(2);
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(minimizer::kAtomFixed)[0] = 1;
    f.span(kAtom_x)[0] = 2;
    f.span(kAtom_fx)[0] = 100;
    f.span(kAtom_fx)[1] = 1;
    // Seed a positive curvature pair with a fixed step. The subsequent
    // rejection exercises LBFGS history reset and a steepest-descent retry.
    optimizer.build({ctx, f});
    for (auto phase : {minimizer::Phase::search_direction, minimizer::Phase::line_search})
        optimizer.launch({ctx, f, slot_of(phase), 0});
    const double origin = f.span(kAtom_x)[1];
    EXPECT_NEAR(origin, 0.01, 1e-8);
    f.span(kAtom_fx)[1] = 0.5;
    f.meta.get(kStress)[2] = 5;
    f.meta.get(kEnergy) = 3;
    int calls = 0;
    ctx.opt.reeval_forces = [&](bool) {
        ++calls;
        EXPECT_EQ(f.span(kAtom_x)[0], 2);
        f.span(kAtom_fx)[0] = -9;
        f.span(kAtom_fx)[1] = -8;
        f.meta.get(kStress)[2] = 0;
        f.meta.get(kEnergy) = 4;
    };
    for (auto phase : {minimizer::Phase::search_direction, minimizer::Phase::line_search})
        optimizer.launch({ctx, f, slot_of(phase), 0});
    EXPECT_GT(calls, 0);
    EXPECT_TRUE(status.stop_requested);
    EXPECT_EQ(f.span(kAtom_fx)[0], 100);
    if constexpr (requires { optimizer.line_search_recoveries(); })
    {
        EXPECT_EQ(optimizer.line_search_recoveries(), 1);
    }
    EXPECT_EQ(f.span(kAtom_fx)[1], 0.5);
    EXPECT_EQ(f.span(kAtom_x)[1], origin);
    EXPECT_EQ(f.meta.get(kStress)[2], 5);
    EXPECT_EQ(f.meta.get(kEnergy), 3);
}

template <class Optimizer>
void expect_cell_energy_change()
{
    using namespace ATV;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    cpu::Context ctx;
    ConvergenceMetrics metrics;
    ctx.loop.metrics = &metrics;
    Optimizer optimizer;
    optimizer.build({ctx, f});
    const auto phase = slot_of(minimizer::Phase::convergence_check);
    f.meta.get(kEnergy) = 3;
    optimizer.launch({ctx, f, phase, 0});
    EXPECT_EQ(metrics.energy_change, 1e30);
    f.meta.get(kEnergy) = -1;
    optimizer.launch({ctx, f, phase, 1});
    EXPECT_EQ(metrics.energy_change, 4);
}

template <class Optimizer>
void expect_invalid_cell_state_rejected()
{
    using namespace ATV;
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_x)[0] = 2;
    f.meta.get(kStress)[0] = 300;
    cpu::Context ctx;
    Optimizer optimizer;
    optimizer.build({ctx, f});
    optimizer.launch({ctx, f, slot_of(minimizer::Phase::search_direction), 0});
    for (bool bad_energy : {false, true})
    {
        const double bad = std::numeric_limits<double>::infinity();
        f.meta.get(kEnergy) = bad_energy ? bad : 0;
        f.span(kAtom_y)[1] = bad_energy ? 0 : bad;
        EXPECT_THROW(optimizer.launch({ctx, f, slot_of(minimizer::Phase::line_search), 0}), std::runtime_error);
        EXPECT_EQ(f.span(kAtom_x)[0], 2);
        EXPECT_EQ(f.box.volume(), 1000);
    }
}

/// @brief The setter of the cell step rejects each bad value and keeps the
///        parameters that it had.
template <class CellOptimizer>
void expect_cell_step_rejects_bad_values()
{
    CellOptimizer cell;
    for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), -1.0})
    {
        EXPECT_THROW(cell.set_cell_step(bad), std::invalid_argument);
        EXPECT_THROW(cell.set_cell_step(0.1, bad), std::invalid_argument);
        EXPECT_THROW(cell.set_cell_step(0.1, 0.1, bad), std::invalid_argument);
        EXPECT_THROW(CellOptimizer{std::copysign(std::numeric_limits<double>::infinity(), bad)}, std::invalid_argument);
    }
    EXPECT_THROW(cell.set_cell_step(0.1, 1.0), std::invalid_argument);
    EXPECT_EQ(cell.alpha0(), 0.05);
    EXPECT_EQ(cell.max_scale(), 0.05);
    EXPECT_FALSE(cell.bulk_mod());
}

template <class Optimizer>
void expect_cell_rejects_fixed()
{
    using namespace ATV;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(minimizer::kAtomFixed)[0] = 1;
    cpu::Context ctx;
    Optimizer optimizer;
    EXPECT_THROW(optimizer.build({ctx, f}), std::invalid_argument);
}

/// @brief A nonfinite force makes every phase throw before the coordinates
///        or the published metrics change.
template <typename Optimizer>
void expect_nonfinite_force_rejected(Optimizer& optimizer)
{
    using namespace ATV;
    SCOPED_TRACE(optimizer.name());
    cpu::Frame frame(1);
    frame.span(kAtom_mass)[0] = 1;
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_x)[0] = 2;
    frame.span(kAtom_fx)[0] = std::numeric_limits<double>::quiet_NaN();
    cpu::Context context;
    ConvergenceMetrics metrics;
    metrics.max_force = 123;
    context.loop.metrics = &metrics;
    optimizer.build({context, frame});
    for (auto phase :
         {minimizer::Phase::search_direction, minimizer::Phase::line_search, minimizer::Phase::convergence_check})
    {
        EXPECT_THROW(optimizer.launch({context, frame, slot_of(phase), 0}), std::runtime_error);
        EXPECT_EQ(frame.span(kAtom_x)[0], 2);
        EXPECT_EQ(metrics.max_force, 123);
    }
}

/// @brief The first convergence check has no previous energy: the published
///        energy change is the "no measurement" sentinel, not zero.
template <typename Optimizer>
void expect_first_measurement_has_no_energy_difference(Optimizer& optimizer)
{
    using namespace ATV;
    SCOPED_TRACE(optimizer.name());
    cpu::Frame frame(1);
    frame.span(kAtom_mass)[0] = 1;
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_fx)[0] = 1;
    cpu::Context context;
    ConvergenceMetrics metrics;
    context.loop.metrics = &metrics;
    optimizer.build({context, frame});
    optimizer.launch({context, frame, slot_of(minimizer::Phase::search_direction), 0});
    optimizer.launch({context, frame, slot_of(minimizer::Phase::convergence_check), 0});
    EXPECT_GT(metrics.energy_change, 1e20);
    optimizer.destroy({context, frame});
}

/// Harmonic well E = ½ Σ x² (forces −x) with an optional energy penalty that
/// makes every displaced trial look uphill, so a line search must fail.
struct HarmonicWell
{
    ATV::cpu::Frame& frame;
    bool uphill = false;
    double origin_energy = 0;
    void evaluate()
    {
        using namespace ATV;
        double e = 0;
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            for (auto [x, fx] :
                 {std::pair{kAtom_x, kAtom_fx}, std::pair{kAtom_y, kAtom_fy}, std::pair{kAtom_z, kAtom_fz}})
            {
                const double v = frame.span(x)[i];
                e += 0.5 * v * v;
                frame.span(fx)[i] = -v;
            }
        }
        frame.meta.get(kEnergy) = uphill ? origin_energy + 1.0 : e;
    }
};

/// @brief One optimizer iteration on the well: direction, line search, the
///        committed force evaluation, convergence check.
template <typename Optimizer>
void optimizer_step(Optimizer& optimizer, ATV::cpu::Context& context, ATV::cpu::Frame& frame, HarmonicWell& well)
{
    using namespace ATV;
    optimizer.launch({context, frame, slot_of(minimizer::Phase::search_direction), 0});
    optimizer.launch({context, frame, slot_of(minimizer::Phase::line_search), 0});
    well.evaluate();
    optimizer.launch({context, frame, slot_of(minimizer::Phase::convergence_check), 0});
}

/// @brief A line search whose every trial is uphill stops the loop
///        unconverged with `reason`, without throwing, and puts back the
///        origin, its forces and its energy.
template <typename Optimizer>
void expect_failed_line_search_stops_at_origin(Optimizer& optimizer, const char* reason)
{
    using namespace ATV;
    SCOPED_TRACE(optimizer.name());
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(50);
    frame.span(kAtom_x)[0] = 1.0;
    frame.span(kAtom_y)[1] = -0.5;
    frame.span(kAtom_z)[1] = 0.25;
    cpu::Context context;
    ConvergenceMetrics metrics;
    IterationStatus status;
    context.loop.metrics = &metrics;
    context.loop.status = &status;
    HarmonicWell well{frame};
    context.opt.reeval_forces = [&](bool) { well.evaluate(); };
    optimizer.build({context, frame});
    well.evaluate();
    // Two ordinary steps build a curvature history and lower the energy.
    for (int s = 0; s < 2; ++s)
        optimizer_step(optimizer, context, frame, well);
    EXPECT_FALSE(status.stop_requested);
    // Now every trial is uphill: the search fails along the current
    // direction (L-BFGS: retries steepest descent, fails again) and stops.
    const double x0 = frame.span(kAtom_x)[0];
    const double y1 = frame.span(kAtom_y)[1];
    well.origin_energy = frame.meta.get(kEnergy);
    well.uphill = true;
    optimizer.launch({context, frame, slot_of(minimizer::Phase::search_direction), 0});
    EXPECT_NO_THROW(optimizer.launch({context, frame, slot_of(minimizer::Phase::line_search), 0}));
    EXPECT_TRUE(status.stop_requested);
    EXPECT_FALSE(status.converged);
    EXPECT_EQ(status.reason, reason);
    // The origin, its forces and its energy are restored.
    EXPECT_EQ(frame.span(kAtom_x)[0], x0);
    EXPECT_EQ(frame.span(kAtom_y)[1], y1);
    EXPECT_EQ(frame.span(kAtom_fx)[0], -x0);
    EXPECT_EQ(frame.meta.get(kEnergy), well.origin_energy);
}

// E = (x² + 4y²)/2. A unit step from (1/32, 1/512) leaves
// (0, -3/512). The next unit step violates Armijo along both the
// history direction and the force. min_alpha=1 allows one trial each.
template <typename Optimizer>
void expect_steepest_retry(Optimizer& optimizer)
{
    using namespace ATV;
    cpu::Frame frame(1);
    frame.span(kAtom_x)[0] = 1.0 / 32;
    frame.span(kAtom_y)[0] = 1.0 / 512;
    auto evaluate = [&] {
        const double x = frame.span(kAtom_x)[0];
        const double y = frame.span(kAtom_y)[0];
        frame.span(kAtom_fx)[0] = -x;
        frame.span(kAtom_fy)[0] = -4 * y;
        frame.meta.get(kEnergy) = 0.5 * (x * x + 4 * y * y);
    };
    evaluate();
    cpu::Context context;
    IterationStatus status;
    context.loop.status = &status;
    int trials = 0;
    context.opt.reeval_forces = [&](bool) {
        ++trials;
        if (trials == 2)
        {
            EXPECT_NE(frame.span(kAtom_x)[0], 0);
        }
        if (trials == 3)
        {
            EXPECT_EQ(frame.span(kAtom_x)[0], 0);
            EXPECT_EQ(frame.span(kAtom_y)[0], 9.0 / 512);
        }
        evaluate();
    };
    optimizer.set_line_search(cpu::minimizer::LineSearchMode::Armijo, 1e-4, 0.9, 0.2, 1.0);
    optimizer.build({context, frame});
    for (int step = 0; step < 2; ++step)
    {
        optimizer.launch({context, frame, slot_of(minimizer::Phase::search_direction), step});
        optimizer.launch({context, frame, slot_of(minimizer::Phase::line_search), step});
        EXPECT_EQ(trials, step == 0 ? 1 : 3);
        EXPECT_EQ(status.stop_requested, step == 1);
    }
    optimizer.destroy({context, frame});
}

// ── Trial-force reuse harness (optimizer mounted in a Minimize) ───────────
//
// Mirrors the accept branch of the `line_search` phase in
// `src/cpu/minimize/lbfgs.cpp` and `cg.cpp`, and the driver side it talks to:
// `Runtime::step_linear_` (the skip), `Runtime::force_slot_trial_invariant_`
// (the gate), `OptimizeServices::trial_forces_reusable` / `forces_current`.
//
// The witness is a launch counter on a closed-form harmonic well that tells
// trial launches from committed ones. Without reuse every iteration pays one
// committed evaluation on top of its trials; with reuse an iteration whose
// accepted step was the last trial pays none — and the trajectory is the same
// bit for bit, because the skipped evaluation would have reproduced the frame.

inline constexpr double kReuseSpring[3] = {1.0, 2.5, 4.0};                       // [eV/Å²]
inline constexpr double kReuseCentre[2][3] = {{0.0, 0.0, 0.0}, {1.2, 0.0, 0.0}}; // [Å]

/// Anisotropic harmonic well, E = ½ Σ k_d (r − c)², counting its launches.
class CountingWell : public ATV::cpu::Potential
{
  public:
    explicit CountingWell(bool invariant) : invariant_(invariant) {}
    [[nodiscard]] int trials() const { return trials_; }
    [[nodiscard]] int committed() const { return committed_; }
    [[nodiscard]] int initial() const { return initial_; }
    [[nodiscard]] std::string name() const override { return "counting_well"; }
    [[nodiscard]] bool trial_invariant() const override { return invariant_; }
    void launch(const ATV::cpu::LaunchContext& ctx) override
    {
        using namespace ATV;
        auto& f = ctx.frame;
        if (ctx.runtime.exec.initializing_forces)
        {
            ++initial_;
        }
        else if (ctx.runtime.exec.trial_evaluation)
        {
            ++trials_;
        }
        else
        {
            ++committed_;
        }
        const StorageReal* x = f.span(kAtom_x);
        const StorageReal* y = f.span(kAtom_y);
        const StorageReal* z = f.span(kAtom_z);
        AccReal* fx = f.span(kAtom_fx);
        AccReal* fy = f.span(kAtom_fy);
        AccReal* fz = f.span(kAtom_fz);
        double e = 0;
        for (int i = 0; i < 2; ++i)
        {
            const double d[3] = {x[i] - kReuseCentre[i][0], y[i] - kReuseCentre[i][1], z[i] - kReuseCentre[i][2]};
            e += 0.5 * (kReuseSpring[0] * d[0] * d[0] + kReuseSpring[1] * d[1] * d[1] + kReuseSpring[2] * d[2] * d[2]);
            fx[i] += -kReuseSpring[0] * d[0];
            fy[i] += -kReuseSpring[1] * d[1];
            fz[i] += -kReuseSpring[2] * d[2];
        }
        f.meta.get(kEnergy) += e;
    }

  private:
    bool invariant_;
    int trials_ = 0;
    int committed_ = 0;
    int initial_ = 0;
};

/// A force-phase component with no physics that does NOT declare itself
/// trial-invariant (the default) — it must veto the reuse.
class OpaqueHook : public ATV::cpu::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "opaque_hook"; }
    void launch(const ATV::cpu::LaunchContext& /*ctx*/) override {}
};

/// @brief Two atoms displaced off the centres of the counting well.
inline ATV::cpu::Frame reuse_displaced_pair()
{
    using namespace ATV;
    cpu::Frame f(2);
    const double x0[2][3] = {{0.40, 0.30, -0.20}, {1.65, -0.25, 0.35}};
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = x0[i][0];
        f.span(kAtom_y)[i] = x0[i][1];
        f.span(kAtom_z)[i] = x0[i][2];
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_type)[i] = 1;
    }
    f.box = cpu::Box::cubic(20.0);
    return f;
}

/// Iterations of every reuse run. The criterion below is never met inside
/// this budget: the loop always runs every iteration, so counts compare
/// against a fixed reference.
inline constexpr int kReuseIterations = 6;

struct ReuseRun
{
    ATV::cpu::Frame frame;
    int trials, committed, initial;
};

/// @brief `kReuseIterations` iterations of `optimizer` on the counting well.
/// @param invariant Whether the well declares itself trial-invariant.
/// @param with_hook Also mount an `OpaqueHook` in the force phase.
template <class Optimizer>
ReuseRun run_on_counting_well(Optimizer optimizer, bool invariant, bool with_hook)
{
    using namespace ATV;
    ReuseRun r{reuse_displaced_pair(), 0, 0, 0};
    CountingWell well(invariant);
    cpu::minimizer::Minimize opt;
    opt.set_optimizer(std::move(optimizer));
    opt.on(ATV::minimizer::Phase::force).add_ref(well, /*order=*/0);
    if (with_hook)
        opt.on(ATV::minimizer::Phase::force).add(OpaqueHook{}, 5);
    opt.add_criterion(cpu::ForceConverged{1e-14, 1e-14, 1e-14, 1e-14, 1e-16});
    opt.build();
    EXPECT_EQ(opt.run(r.frame, kReuseIterations), kReuseIterations);
    r.trials = well.trials();
    r.committed = well.committed();
    r.initial = well.initial();
    return r;
}

/// @brief Positions, forces and energy of the two atoms are bit-identical.
inline void expect_same_state(const ATV::cpu::Frame& a, const ATV::cpu::Frame& b)
{
    using namespace ATV;
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_EQ(a.span(kAtom_x)[i], b.span(kAtom_x)[i]);
        EXPECT_EQ(a.span(kAtom_y)[i], b.span(kAtom_y)[i]);
        EXPECT_EQ(a.span(kAtom_z)[i], b.span(kAtom_z)[i]);
        EXPECT_EQ(a.span(kAtom_fx)[i], b.span(kAtom_fx)[i]);
        EXPECT_EQ(a.span(kAtom_fy)[i], b.span(kAtom_fy)[i]);
        EXPECT_EQ(a.span(kAtom_fz)[i], b.span(kAtom_fz)[i]);
    }
    EXPECT_EQ(a.meta.get(kEnergy), b.meta.get(kEnergy));
}

/// @brief With a trial-invariant force phase the committed replay of the
///        accepted trial is skipped, and nothing else changes.
/// @return The reusing run, for class-specific follow-up assertions.
template <class Optimizer>
ReuseRun expect_accepted_trial_forces_reused()
{
    const ReuseRun reuse = run_on_counting_well(Optimizer{}, true, false);
    const ReuseRun replay = run_on_counting_well(Optimizer{}, false, false);
    // Without reuse: one committed evaluation per iteration.
    EXPECT_EQ(replay.committed, kReuseIterations);
    // With reuse: strictly fewer, and nothing else changes.
    EXPECT_LT(reuse.committed, kReuseIterations);
    EXPECT_EQ(reuse.trials, replay.trials);
    expect_same_state(reuse.frame, replay.frame);
    return reuse;
}

} // namespace atv_test::minimize
