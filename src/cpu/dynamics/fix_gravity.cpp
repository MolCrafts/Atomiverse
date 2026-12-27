#include "atomiverse/cpu/dynamics/fix_gravity.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"

namespace ATV::cpu::md {

FixGravity::FixGravity(double magnitude, double dx, double dy, double dz) {
    if (!std::isfinite(magnitude) || !std::isfinite(dx) || !std::isfinite(dy)
        || !std::isfinite(dz))
        throw std::invalid_argument(
            "FixGravity: use finite magnitude and direction");
    const double scale = std::max({std::abs(dx), std::abs(dy), std::abs(dz)});
    if (scale == 0)
        throw std::invalid_argument("FixGravity: supply a nonzero direction");
    dx /= scale;
    dy /= scale;
    dz /= scale;
    const double norm = std::sqrt(dx * dx + dy * dy + dz * dz);
    bx_ = magnitude * (dx / norm);
    by_ = magnitude * (dy / norm);
    bz_ = magnitude * (dz / norm);
}

void FixGravity::launch(const LaunchContext& ctx) {
    auto& frame = ctx.frame;
    const int n = owned_count(ctx);
    const StorageReal* __restrict mass = frame.span(kAtom_mass);
    const StorageReal* __restrict x = frame.span(kAtom_x);
    const StorageReal* __restrict y = frame.span(kAtom_y);
    const StorageReal* __restrict z = frame.span(kAtom_z);
    [[maybe_unused]] const int team = device::team_for(n, 4096);
    double energy = 0;
    // LAMMPS FixGravity::post_force uses stored coordinates even across wraps.
    // FP64 reduction order may vary with the team (relative gate 1e-8).
    if (ctx.forces_requested) {
        AccReal* __restrict fx = frame.span(kAtom_fx);
        AccReal* __restrict fy = frame.span(kAtom_fy);
        AccReal* __restrict fz = frame.span(kAtom_fz);
#pragma omp parallel for simd schedule(static)                                 \
    num_threads(team) if (parallel : team > 1) reduction(+ : energy)
        for (int i = 0; i < n; ++i) {
            const double ax = mass[i] * bx_;
            const double ay = mass[i] * by_;
            const double az = mass[i] * bz_;
            fx[i] += ax;
            fy[i] += ay;
            fz[i] += az;
            energy -= ax * x[i] + ay * y[i] + az * z[i];
        }
    } else {
#pragma omp parallel for simd schedule(static)                                 \
    num_threads(team) if (parallel : team > 1) reduction(+ : energy)
        for (int i = 0; i < n; ++i)
            energy -= mass[i] * (bx_ * x[i] + by_ * y[i] + bz_ * z[i]);
    }
    last_energy_ = energy;
    frame.meta.get(kEnergy) += energy;
}

} // namespace ATV::cpu::md
