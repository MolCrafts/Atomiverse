/// @file tests/cpu/montecarlo/mc_test_helpers.h
/// @brief Harnesses shared by the per-class Monte Carlo tests: the context
///        plumbing a Mover expects from an MC preset (test_volume_move.cpp,
///        test_insert_delete_move.cpp, test_move_selector.cpp) and the
///        `LoopState` an `OutcomePolicy` reads (test_gcmc.cpp,
///        test_npt_mc.cpp).
#pragma once

#include <random>

#include "atomiverse/core/mat3.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/driver/outcome_policy.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

namespace atv_test::montecarlo
{

/// @brief Owns the context plumbing a Mover expects from an MC preset.
struct MoverHarness
{
    ATV::cpu::Frame frame;
    ATV::cpu::Context ctx{};
    ATV::cpu::mc::Transaction txn{};
    std::mt19937_64 rng{7u};

    explicit MoverHarness(int n) : frame(n)
    {
        for (int i = 0; i < n; ++i)
        {
            frame.span(ATV::kAtom_x)[i] = 1.0 + i;
            frame.span(ATV::kAtom_y)[i] = 2.0 + i;
            frame.span(ATV::kAtom_z)[i] = 3.0 + i;
            frame.span(ATV::kAtom_mass)[i] = 39.948;
            frame.span(ATV::kAtom_type)[i] = 1;
            frame.span(ATV::kAtom_atomic_number)[i] = 18;
        }
        frame.box.set_cell(ATV::Mat3::diagonal(10.0, 10.0, 10.0));
        ctx.mc.proposal = &txn;
        ctx.mc.rng = &rng;
    }

    ATV::cpu::LaunchContext launch(int step = 0) { return ATV::cpu::LaunchContext{ctx, frame, /*stage=*/0, step}; }
};

/// @brief Minimal harness owning everything a `LoopState` borrows.
struct PolicyHarness
{
    ATV::cpu::Frame frame{4};
    ATV::cpu::Context ctx{};
    ATV::cpu::mc::Transaction txn{};
    ATV::ConvergenceMetrics metrics{};
    std::mt19937_64 rng{99u};

    PolicyHarness()
    {
        frame.box.set_cell(ATV::Mat3::diagonal(20.0, 20.0, 20.0));
        ctx.mc.proposal = &txn;
        ctx.mc.rng = &rng;
    }

    [[nodiscard]] ATV::cpu::LoopState state(int iteration = 0) const
    {
        return ATV::cpu::LoopState{iteration, frame, ctx, metrics};
    }

    void stamp(ATV::cpu::mc::Transaction::Verb v)
    {
        txn.verb = v;
        txn.log_proposal_ratio = 0.0;
        txn.exchange_mass.reset();
    }
};

} // namespace atv_test::montecarlo
