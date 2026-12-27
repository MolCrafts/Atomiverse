/// @file cpu/dynamics/velocity_verlet.cpp
/// @brief CPU VelocityVerlet implementation with OpenMP.

#include "atomiverse/cpu/dynamics/velocity_verlet.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"

#include <cmath>
#include <stdexcept>

namespace ATV {
namespace cpu {
namespace md {

// ── VelocityVerlet ───────────────────────────────────────────────

VelocityVerlet::VelocityVerlet(double dt) : dt_(dt) {}

void VelocityVerlet::build(const BuildContext& ctx) {
    const auto mass = ctx.frame.span(kAtom_mass);
    for (int i = 0; i < ctx.frame.nlocal(); ++i)
        if (mass[i] < 0 || !std::isfinite(mass[i]))
            throw std::invalid_argument(
                "VelocityVerlet: set finite nonnegative masses");
}

void VelocityVerlet::launch(const cpu::LaunchContext& ctx) {
    auto& f = ctx.frame;
    const int n = owned_count(ctx);

    const StorageReal* __restrict sp_mass = f.span(kAtom_mass);
    StorageReal* __restrict sp_vx = f.span(kAtom_vx);
    StorageReal* __restrict sp_vy = f.span(kAtom_vy);
    StorageReal* __restrict sp_vz = f.span(kAtom_vz);
    const AccReal* __restrict sp_fx = f.span(kAtom_fx);
    const AccReal* __restrict sp_fy = f.span(kAtom_fy);
    const AccReal* __restrict sp_fz = f.span(kAtom_fz);
    // LAMMPS FixNVE::initial_integrate_respa / final_integrate_respa: each
    // level kicks with its own step; only the innermost level drifts.
    const int level = ctx.runtime.md.respa_level;
    const auto* respa = level >= 0 ? ctx.runtime.md.respa : nullptr;
    const double dt = respa ? respa->step(level, dt_) : dt_;
    const double dtf = ctx.runtime.units.velocity_impulse(0.5 * dt);
    const bool drift = !respa || level == 0;
    // The team only once two workers each get enough owned rows to
    // amortize its overhead (`device::team_for`).
    constexpr int kRowsPerThread = 4096;
    const int team = device::team_for(n, kRowsPerThread);
    // Even an inactive OpenMP parallel region enters the runtime twice
    // per step. Keep SIMD on the calling thread without entering a team.
    const auto for_rows = [n, team](auto update) {
        if (team == 1) {
#pragma omp simd
            for (int i = 0; i < n; ++i)
                update(i);
        } else {
#pragma omp parallel for simd schedule(static) num_threads(team)
            for (int i = 0; i < n; ++i)
                update(i);
        }
    };

    if (ctx.at(ATV::md::Phase::initial_integrate) && drift) {
        StorageReal* __restrict sp_x = f.span(kAtom_x);
        StorageReal* __restrict sp_y = f.span(kAtom_y);
        StorageReal* __restrict sp_z = f.span(kAtom_z);

        for_rows([&](int i) {
            if (sp_mass[i] == 0)
                return;
            const double dtfm = dtf / sp_mass[i];
            sp_vx[i] += dtfm * sp_fx[i];
            sp_vy[i] += dtfm * sp_fy[i];
            sp_vz[i] += dtfm * sp_fz[i];
            sp_x[i] += dt * sp_vx[i];
            sp_y[i] += dt * sp_vy[i];
            sp_z[i] += dt * sp_vz[i];
        });
    } else if (ctx.at(ATV::md::Phase::initial_integrate)
               || ctx.at(ATV::md::Phase::final_integrate)) {
        for_rows([&](int i) {
            if (sp_mass[i] == 0)
                return;
            const double dtfm = dtf / sp_mass[i];
            sp_vx[i] += dtfm * sp_fx[i];
            sp_vy[i] += dtfm * sp_fy[i];
            sp_vz[i] += dtfm * sp_fz[i];
        });
    }
}

} // namespace md
} // namespace cpu
} // namespace ATV
