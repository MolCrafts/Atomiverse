/// @file src/cpu/dynamics/fix_wall_lj1043.cpp
#include "atomiverse/cpu/dynamics/fix_wall_lj1043.h"

#include "atomiverse/core/steele.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"

namespace ATV {
namespace cpu {
namespace md {

FixWallLJ1043::FixWallLJ1043(int axis_, int side_, double wall_pos_,
                             double epsilon_, double sigma_, double cutoff_)
    : axis(axis_), side(side_), wall_pos(wall_pos_), epsilon(epsilon_),
      sigma(sigma_), cutoff(cutoff_) {
    ATV::md::internal::validate_steele(axis, side, epsilon, sigma, cutoff);
}

void FixWallLJ1043::launch(const cpu::LaunchContext& ctx) {
    // Honour public-member edits between launches.
    const ATV::md::internal::Steele wall(epsilon, sigma, cutoff);

    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const int dim = axis;
    const int sgn = side; // -1 lo, +1 hi
    const double coord = wall_pos;
    const double rc = cutoff;

    const StorageReal* __restrict x = (dim == 0)   ? f.span(kAtom_x)
                                      : (dim == 1) ? f.span(kAtom_y)
                                                   : f.span(kAtom_z);
    AccReal* __restrict force = (dim == 0)   ? f.span(kAtom_fx)
                                : (dim == 1) ? f.span(kAtom_fy)
                                             : f.span(kAtom_fz);

    double u = 0.0;
    const bool want_force = ctx.forces_requested;

    // Lowest owned index found on or behind the wall; `n` means "none". A throw
    // cannot leave an OpenMP region, so the condition is collected with a `min`
    // reduction (LAMMPS's `onflag` shape) and raised after the loop. `min` makes
    // the reported atom independent of the thread count.
    int on_wall_i = n;

#pragma omp parallel for reduction(+ : u) reduction(min : on_wall_i)           \
    schedule(static)
    for (int i = 0; i < n; ++i) {
        // delta = distance into the fluid half-space (LAMMPS wall_particle).
        const double xi = static_cast<double>(x[i]);
        double delta;
        if (sgn < 0)
            delta = xi - coord; // lo: atom above wall
        else
            delta = coord - xi; // hi: atom below wall

        if (delta <= 0.0) {
            // The 10-4-3 potential diverges as r->0+ and its third term has a
            // pole at r = -(0.61/sqrt2)*sigma, so it has no value for r <= 0.
            // Skipping the atom would make the wall vanish for it permanently
            // (F = 0 => it can never re-enter) and break energy conservation.
            on_wall_i = i < on_wall_i ? i : on_wall_i;
            continue;
        }
        if (delta > rc)
            continue;

        const auto point = wall.evaluate(delta, sgn, rc);
        if (want_force)
            force[i] += point.force;
        u += point.energy;
    }

    // Raise before any of this launch's energy reaches the Frame: a
    // configuration with no defined wall energy must not deposit a partial one.
    if (on_wall_i < n) {
        ATV::md::internal::throw_steele_contact(on_wall_i, dim, sgn, coord,
                                                x[on_wall_i]);
    }

    last_u_ = u;
    f.meta.get(kEnergy) += u;
}

} // namespace md
} // namespace cpu
} // namespace ATV
