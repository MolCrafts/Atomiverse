/// @file cpu/dynamics/nve_limit.cpp
/// @brief CPU velocity-Verlet with a per-step displacement (distance)
///        cap. LAMMPS `fix nve/limit` (`lammps/src/fix_nve_limit.cpp`).
///
/// Audit verdict (spec lammps-api-align-02-nve): ALIGNED. The cap below
/// reproduces `fix_nve_limit.cpp` exactly — `vmax = xmax/dt` mirrors
/// `vlimitsq = (xlimit/dtv)^2` (L66), the Euclidean `vsq = v·v` test
/// matches L105/L168, the rescale `s = vmax/sqrt(vsq)` is algebraically
/// identical to LAMMPS `scale = sqrt(vlimitsq/vsq)`, and the cap is
/// applied in BOTH the `initial_integrate` and `final_integrate`
/// branches (matching `FixNVELimit::initial_integrate`/`final_integrate`).

#include "atomiverse/cpu/dynamics/nve_limit.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/owned_range.h"

#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <xsimd/xsimd.hpp>

namespace ATV {
namespace cpu {
namespace md {

NVELimit::NVELimit(double dt, double xmax) : dt_(dt), xmax_(xmax) {
    if (!std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument("NVELimit: dt must be finite and positive");
    if (!std::isfinite(xmax) || xmax <= 0)
        throw std::invalid_argument(
            "NVELimit: xmax must be finite and positive");
}

void NVELimit::build(const cpu::BuildContext& ctx) {
    const auto mass = ctx.frame.span(kAtom_mass);
    for (int i = 0; i < ctx.frame.nlocal(); ++i)
        if (mass[i] < 0 || !std::isfinite(mass[i]))
            throw std::invalid_argument(
                "NVELimit: set finite nonnegative masses");
}

void NVELimit::launch(const cpu::LaunchContext& ctx) {
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const double vmax = xmax_ / dt_;
    const double vmax_sq = vmax * vmax;
    const double dtf = ctx.runtime.units.velocity_impulse(0.5 * dt_);

    // Hoisted once for both branches -- the launch-boundary rule.
    const StorageReal* __restrict sp_mass = f.span(kAtom_mass);
    StorageReal* __restrict sp_vx = f.span(kAtom_vx);
    StorageReal* __restrict sp_vy = f.span(kAtom_vy);
    StorageReal* __restrict sp_vz = f.span(kAtom_vz);
    const AccReal* __restrict sp_fx = f.span(kAtom_fx);
    const AccReal* __restrict sp_fy = f.span(kAtom_fy);
    const AccReal* __restrict sp_fz = f.span(kAtom_fz);
    StorageReal* __restrict sp_x = f.span(kAtom_x);
    StorageReal* __restrict sp_y = f.span(kAtom_y);
    StorageReal* __restrict sp_z = f.span(kAtom_z);

    const bool drift = ctx.at(ATV::md::Phase::initial_integrate);
    if (!drift && !ctx.at(ATV::md::Phase::final_integrate))
        return;

    using Batch = xsimd::batch<double>;
    constexpr int width = Batch::size;
    // Keep the storage rounding after each kick for float frames. The
    // scalar loop also handles any incomplete final batch.
    constexpr bool wide = std::is_same_v<StorageReal, double>;
    const int end = wide ? n - n % width : 0;
    if (end > 0) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < end; i += width) {
            const auto mass = Batch::load_unaligned(sp_mass + i);
            const auto fixed = mass == Batch(0.);
            const auto impulse =
                Batch(dtf) / xsimd::select(fixed, Batch(1.), mass);
            const auto vx = Batch::load_unaligned(sp_vx + i);
            const auto vy = Batch::load_unaligned(sp_vy + i);
            const auto vz = Batch::load_unaligned(sp_vz + i);
            auto u = vx + impulse * Batch::load_unaligned(sp_fx + i);
            auto v = vy + impulse * Batch::load_unaligned(sp_fy + i);
            auto w = vz + impulse * Batch::load_unaligned(sp_fz + i);
            const auto vsq = u * u + v * v + w * w;
            const auto clip = vsq > Batch(vmax_sq);
            if (xsimd::any(clip)) {
                const Batch one(1.);
                const auto scale = xsimd::select(
                    clip,
                    Batch(vmax) / xsimd::sqrt(xsimd::select(clip, vsq, one)),
                    one);
                u *= scale;
                v *= scale;
                w *= scale;
            }
            xsimd::select(fixed, vx, u).store_unaligned(sp_vx + i);
            xsimd::select(fixed, vy, v).store_unaligned(sp_vy + i);
            xsimd::select(fixed, vz, w).store_unaligned(sp_vz + i);
            if (drift) {
                const auto advance = [&](StorageReal* pos, Batch speed) {
                    const auto x = Batch::load_unaligned(pos + i);
                    xsimd::select(fixed, x, x + Batch(dt_) * speed)
                        .store_unaligned(pos + i);
                };
                advance(sp_x, u);
                advance(sp_y, v);
                advance(sp_z, w);
            }
        }
    }
    if (end == n)
        return;
#pragma omp parallel for schedule(static) if (!wide)
    for (int i = end; i < n; ++i) {
        if (sp_mass[i] == 0)
            continue;
        const double dtfm = dtf / sp_mass[i];
        sp_vx[i] += dtfm * sp_fx[i];
        sp_vy[i] += dtfm * sp_fy[i];
        sp_vz[i] += dtfm * sp_fz[i];

        const double vsq =
            sp_vx[i] * sp_vx[i] + sp_vy[i] * sp_vy[i] + sp_vz[i] * sp_vz[i];
        if (vsq > vmax_sq) {
            const double s = vmax / std::sqrt(vsq);
            sp_vx[i] *= s;
            sp_vy[i] *= s;
            sp_vz[i] *= s;
        }
        if (drift) {
            sp_x[i] += dt_ * sp_vx[i];
            sp_y[i] += dt_ * sp_vy[i];
            sp_z[i] += dt_ * sp_vz[i];
        }
    }
}

} // namespace md
} // namespace cpu
} // namespace ATV
