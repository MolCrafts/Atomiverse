#include "atomiverse/cpu/dynamics/fix_wall_reflect.h"

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"

namespace ATV::cpu::md {

FixWallReflect::FixWallReflect(int axis, int side, double wall_pos)
    : axis_(axis), side_(side), plane_(wall_pos) {
    if (axis < 0 || axis > 2 || (side != -1 && side != 1)
        || !std::isfinite(wall_pos))
        throw std::invalid_argument(
            "FixWallReflect: use axis 0..2, side -1 or +1 and finite wall_pos");
}

void FixWallReflect::build(const BuildContext& ctx) {
    if (ctx.frame.box.volume() != 0)
        throw std::invalid_argument(
            "FixWallReflect: omit the periodic box from the Frame");
}

void FixWallReflect::launch(const LaunchContext& ctx) {
    const ColKey<StorageReal> positions[] = {kAtom_x, kAtom_y, kAtom_z};
    const ColKey<StorageReal> velocities[] = {kAtom_vx, kAtom_vy, kAtom_vz};
    auto* __restrict x = ctx.frame.span(positions[axis_]).data();
    auto* __restrict v = ctx.frame.span(velocities[axis_]).data();
    const int n = owned_count(ctx);
    const double c = plane_;
    [[maybe_unused]] const int team = device::team_for(n, 4096);
    // LAMMPS FixWallReflect::wall_particle, specialized by face direction.
    auto reflect = [&]<bool low>() {
#pragma omp parallel for simd schedule(static)                                 \
    num_threads(team) if (parallel : team > 1)
        for (int i = 0; i < n; ++i) {
            if (low ? x[i] < c : x[i] > c) {
                x[i] = low ? c + (c - x[i]) : c - (x[i] - c);
                v[i] = -v[i];
            }
        }
    };
    if (side_ < 0)
        reflect.operator()<true>();
    else
        reflect.operator()<false>();
}

} // namespace ATV::cpu::md
