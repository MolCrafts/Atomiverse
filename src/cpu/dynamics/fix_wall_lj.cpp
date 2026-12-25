#include "atomiverse/cpu/dynamics/fix_wall_lj.h"

#include <algorithm>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"

namespace ATV::cpu::md {
namespace {
template <int P>
double apply_wall(const LaunchContext& ctx,
                  const ATV::md::internal::WallLJ<P>& wall) {
    auto& frame = ctx.frame;
    const int n = owned_count(ctx);
    if (!n)
        return 0;
    const ColKey<StorageReal> positions[] = {kAtom_x, kAtom_y, kAtom_z};
    const ColKey<AccReal> forces[] = {kAtom_fx, kAtom_fy, kAtom_fz};
    const auto* x = frame.span(positions[wall.axis]).data();

    // Reject the entire face before writing even the first atom's force.
    int bad = n;
#pragma omp parallel for schedule(static) reduction(min : bad)
    for (int i = 0; i < n; ++i)
        if (!(wall.side * (wall.plane - x[i]) > 0))
            bad = std::min(bad, i);
    if (bad < n)
        throw std::runtime_error("Particle on or inside fix wall surface: atom "
                                 + std::to_string(bad) + " on axis "
                                 + "xyz"[wall.axis] + ", plane "
                                 + std::to_string(wall.plane) + ", coordinate "
                                 + std::to_string(x[bad]));

    auto* force =
        ctx.forces_requested ? frame.span(forces[wall.axis]).data() : nullptr;
    double energy = 0, virial = 0, reaction = 0;
#pragma omp parallel for schedule(static)                                      \
    reduction(+ : energy, virial, reaction)
    for (int i = 0; i < n; ++i) {
        const double d = wall.side * (wall.plane - x[i]);
        if (d >= wall.cutoff)
            continue;
        const auto point = wall.evaluate(d);
        const double fwall = wall.side * point.normal_force;
        if (force)
            force[i] -= fwall;
        energy += point.energy;
        reaction += fwall;
        if (ctx.stress_requested)
            virial += d * point.normal_force;
    }
    frame.meta.get(kEnergy) += energy;
    if (ctx.stress_requested)
        frame.meta.get(kStress)[wall.axis] += virial;
    return reaction;
}
} // namespace
void FixWallLJ93::launch(const LaunchContext& ctx) {
    reaction_ = apply_wall(ctx, wall_);
}
void FixWallLJ126::launch(const LaunchContext& ctx) {
    reaction_ = apply_wall(ctx, wall_);
}
} // namespace ATV::cpu::md
