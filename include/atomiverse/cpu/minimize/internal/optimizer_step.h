/// @file cpu/minimize/internal/optimizer_step.h
/// @brief The steps that CG, L-BFGS and FIRE share: noticing migrated rows,
///        measuring an iteration and marking trial evaluations.
#pragma once

#include "atomiverse/core/optimization_record.h"
#include "atomiverse/cpu/frame/internal/search_axes.h"
#include "atomiverse/cpu/minimize/global_reduce.h"
#include "atomiverse/cpu/minimize/vector_loop.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

namespace ATV::cpu::minimizer::internal
{

/// The generation before the first launch.
inline constexpr std::uint64_t kNoGeneration = ~std::uint64_t{0};

/// @brief Whether atom migration reordered the local rows since the last call,
///        which makes every vector kept from the previous step meaningless.
/// The generation grows in lockstep on every rank, so the answer is uniform.
inline bool rows_migrated(const LaunchContext& ctx, std::uint64_t& last_generation)
{
    const std::uint64_t now = multi_rank_dd(ctx.runtime) ? ctx.runtime.md.dd->neighbor_generation : 0;
    const std::uint64_t before = last_generation;
    last_generation = now;
    return before != kNoGeneration && now != before;
}

/// @brief Measure the geometry whose forces are in the Frame and publish the
///        loop metrics. A Criterion judges them.
/// @param step Iteration number of the record.
/// @param mask Locked Cartesian components of the owned rows.
/// @param previous Interleaved coordinates of the previous step or null.
/// @param previous_energy Energy of the previous measurement, if there is one.
/// Collective: every rank must call it.
inline ATV::minimizer::OptRecord measure_step(const LaunchContext& ctx, BigInt step,
                                              const cpu::internal::SearchAxes& mask, const double* previous,
                                              std::optional<double> previous_energy)
{
    const auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const AccReal* fx = f.span(kAtom_fx);
    const AccReal* fy = f.span(kAtom_fy);
    const AccReal* fz = f.span(kAtom_fz);
    double sum_f2 = 0;
    double max_f2 = 0;
    force_norms_local(fx, fy, fz, n, sum_f2, max_f2, nullptr, mask.data());

    double sum_d2 = 0;
    double max_d = 0;
    if (previous)
    {
        const StorageReal* x = f.span(kAtom_x);
        const StorageReal* y = f.span(kAtom_y);
        const StorageReal* z = f.span(kAtom_z);
        displacement_norms_local(x, y, z, previous, n, sum_d2, max_d, nullptr, mask.data());
    }

    double sums[3] = {sum_f2, sum_d2, static_cast<double>(mask.free_count(n))};
    global_sum(ctx, sums, 3);
    double maxs[2] = {std::sqrt(max_f2), max_d};
    global_max(ctx, maxs, 2);
    const double components = std::max(sums[2], 1.0);

    ATV::minimizer::OptRecord rec;
    rec.step = step;
    rec.energy = f.meta.get(kEnergy);
    rec.max_force = maxs[0];
    rec.rms_force = std::sqrt(sums[0] / components);
    rec.max_displacement = maxs[1];
    rec.rms_displacement = previous ? std::sqrt(sums[1] / components) : 0.0;
    rec.energy_change = previous_energy ? std::abs(rec.energy - *previous_energy) : 1e30;
    if (ConvergenceMetrics* m = ctx.runtime.loop.metrics)
    {
        m->energy = rec.energy;
        m->max_force = rec.max_force;
        m->rms_force = rec.rms_force;
        m->max_displacement = rec.max_displacement;
        m->rms_displacement = rec.rms_displacement;
        m->energy_change = rec.energy_change;
        m->has_displacement = previous != nullptr;
    }
    return rec;
}

/// @brief Marks the evaluations in its scope as trials: no migration, no
///        commit of electronic history.
class TrialScope
{
  public:
    explicit TrialScope(Context& context)
        : context_(context), search_(context.opt.line_search_trial), evaluation_(context.exec.trial_evaluation)
    {
        context.opt.line_search_trial = true;
        context.exec.trial_evaluation = true;
    }
    TrialScope(const TrialScope&) = delete;
    TrialScope& operator=(const TrialScope&) = delete;
    ~TrialScope()
    {
        context_.opt.line_search_trial = search_;
        context_.exec.trial_evaluation = evaluation_;
    }

  private:
    Context& context_;
    bool search_, evaluation_;
};

} // namespace ATV::cpu::minimizer::internal
