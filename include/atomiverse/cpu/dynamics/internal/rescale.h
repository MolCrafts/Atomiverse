/// @file cpu/dynamics/internal/rescale.h
/// @brief Uniform velocity correction after kinetic reduction.
#pragma once

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"

#include <cmath>

namespace ATV::cpu::md::internal
{
/// All kinetic moments are quadratic in velocity. One pass over owned
/// atoms and a scalar update of the global moments avoid a second reduction.
inline void rescale_velocities(const cpu::LaunchContext& ctx, double ratio)
{
    if (ratio == 1)
        return;
    auto& f = ctx.frame;
    const double scale = std::sqrt(ratio);
    const int n = owned_count(ctx);
    StorageReal* __restrict vx = f.span(kAtom_vx);
    StorageReal* __restrict vy = f.span(kAtom_vy);
    StorageReal* __restrict vz = f.span(kAtom_vz);
    constexpr int kRowsPerThread = 16384;
    [[maybe_unused]] const int team = device::team_for(n, kRowsPerThread);
#pragma omp parallel for simd schedule(static) num_threads(team) if (parallel : team > 1)
    for (int i = 0; i < n; ++i)
    {
        vx[i] *= scale;
        vy[i] *= scale;
        vz[i] *= scale;
    }
    f.meta.get(kKinetic) *= ratio;
    ATV::md::rescale_kinetic_stress(f.meta.get(kStressKinetic).data(), scale, scale, scale);
}
} // namespace ATV::cpu::md::internal
