#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/minimize/global_reduce.h"

namespace ATV::cpu::minimizer::internal
{

// Feed the existing collective parameter check. A disconnected atom can have
// finite force and virial even when its coordinates cannot be remapped.
inline bool invalid_cell_state(const LaunchContext& ctx,
                               double coordinate_limit = std::numeric_limits<StorageReal>::max())
{
    const auto& f = ctx.frame;
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    const int n = owned_count(ctx);
    int invalid = 0;
#pragma omp parallel for simd schedule(static) reduction(| : invalid) if (parallel : n >= kParallelMinElements)
    for (int i = 0; i < n; ++i)
    {
        invalid |= static_cast<int>(!(std::abs(x[i]) <= coordinate_limit)) |
                   static_cast<int>(!(std::abs(y[i]) <= coordinate_limit)) |
                   static_cast<int>(!(std::abs(z[i]) <= coordinate_limit));
    }
    const double volume = f.box.volume();
    return (invalid != 0) || !std::isfinite(f.meta.get(kEnergy)) || !(volume > 0) || !std::isfinite(volume);
}

// Both affine optimizers publish actual forces and displacements.
// The cell criterion independently reads the refreshed Frame virial.
inline void publish_cell_metrics(const LaunchContext& ctx, double max_disp, double rms_disp, bool moved,
                                 double& previous, bool& has_previous)
{
    const auto& f = ctx.frame;
    const int n = owned_count(ctx);
    double sum_f2 = 0;
    double max_f2 = 0;
    force_norms_local<AccReal>(f.span(kAtom_fx), f.span(kAtom_fy), f.span(kAtom_fz), n, sum_f2, max_f2, nullptr);
    const double max_force = global_max(ctx, std::sqrt(max_f2));
    double sums[2] = {sum_f2, static_cast<double>(n)};
    global_sum(ctx, sums, 2);
    const double energy = f.meta.get(kEnergy);
    if (ConvergenceMetrics* m = ctx.runtime.loop.metrics)
    {
        m->energy = energy;
        m->max_force = max_force;
        m->rms_force = std::sqrt(sums[0] / (3 * std::max(sums[1], 1.0)));
        m->max_displacement = max_disp;
        m->rms_displacement = rms_disp;
        m->energy_change = has_previous ? std::fabs(energy - previous) : 1e30;
        m->has_displacement = moved;
    }
    previous = energy;
    has_previous = true;
}

} // namespace ATV::cpu::minimizer::internal
