/// @file src/cpu/dynamics/fix_addforce.cpp
#include "atomiverse/cpu/dynamics/fix_addforce.h"

#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"

namespace ATV::cpu::md
{

void FixAddForce::launch(const cpu::LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const int n = owned_count(ctx);

    const double fx_add = Fx_;
    const double fy_add = Fy_;
    const double fz_add = Fz_;
    const int tid = type_id_;

    const int* type = f.span(kAtom_type);
    const StorageReal* __restrict x = f.span(kAtom_x);
    const StorageReal* __restrict y = f.span(kAtom_y);
    const StorageReal* __restrict z = f.span(kAtom_z);
    const ImageInt* image = std::as_const(f).span(kAtom_image);
    AccReal* __restrict fx = f.span(kAtom_fx);
    AccReal* __restrict fy = f.span(kAtom_fy);
    AccReal* __restrict fz = f.span(kAtom_fz);

    double sx = 0.0;
    double sy = 0.0;
    double sz = 0.0;
    const bool want_force = ctx.forces_requested;

#pragma omp parallel for reduction(+ : sx, sy, sz) schedule(static)
    for (int i = 0; i < n; ++i)
    {
        if (type[i] != tid)
            continue;

        if (want_force)
        {
            fx[i] += fx_add;
            fy[i] += fy_add;
            fz[i] += fz_add;
        }
        const auto shift = cpu::internal::image_offset(f.box, image, i);
        sx += x[i] + shift[0];
        sy += y[i] + shift[1];
        sz += z[i] + shift[2];
    }

    // A uniform force factors out of both sums. For R -> (I + A)R,
    // -dU/dA_ab = F_a sum_i R_ib, including the unsymmetrized shears.
    last_u_ = -(fx_add * sx + fy_add * sy + fz_add * sz);
    f.meta.get(kEnergy) += last_u_;
    if (virial_ && ctx.stress_requested)
    {
        auto& w = f.meta.get(kStress);
        w[0] += fx_add * sx;
        w[1] += fy_add * sy;
        w[2] += fz_add * sz;
        w[3] += fx_add * sy;
        w[4] += fx_add * sz;
        w[5] += fy_add * sz;
    }
}

} // namespace ATV::cpu::md
