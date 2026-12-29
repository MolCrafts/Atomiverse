/// @file src/cpu/dynamics/fix_wall_lj1043.cpp
#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/dynamics/fix_wall_lj1043.h"

#include "atomiverse/core/steele.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"

namespace ATV::cpu::md
{

FixWallLJ1043::FixWallLJ1043(int axis, int side, double wall_pos, double epsilon, double sigma, double cutoff)
    : axis_(axis), side_(side), wall_pos_(wall_pos), epsilon_(epsilon), sigma_(sigma), cutoff_(cutoff)
{
    ATV::md::internal::validate_steele(axis, side, epsilon, sigma, cutoff);
    if (!std::isfinite(wall_pos))
        throw std::invalid_argument("FixWallLJ1043: wall_pos must be finite [Å]");
}

void FixWallLJ1043::launch(const cpu::LaunchContext& ctx)
{
    const ATV::md::internal::Steele wall(epsilon_, sigma_, cutoff_);

    auto& f = ctx.frame;
    const int n = owned_count(ctx);

    const StorageReal* __restrict x = (axis_ == 0) ? f.span(kAtom_x) : (axis_ == 1) ? f.span(kAtom_y) : f.span(kAtom_z);
    AccReal* __restrict force = (axis_ == 0) ? f.span(kAtom_fx) : (axis_ == 1) ? f.span(kAtom_fy) : f.span(kAtom_fz);

    double u = 0.0;
    const bool want_force = ctx.forces_requested;

    // Lowest owned index found on or behind the wall; `n` means "none". A throw
    // cannot leave an OpenMP region, so the condition is collected with a `min`
    // reduction and raised after the loop. `min` makes the reported atom
    // independent of the thread count.
    int on_wall_i = n;

#pragma omp parallel for reduction(+ : u) reduction(min : on_wall_i) schedule(static)
    for (int i = 0; i < n; ++i)
    {
        // delta = distance into the fluid half-space.
        const auto xi = static_cast<double>(x[i]);
        const double delta = side_ * (wall_pos_ - xi);

        if (delta <= 0.0)
        {
            // The 10-4-3 potential diverges as r->0+ and its third term has a
            // pole at r = -(0.61/sqrt2)*sigma, so it has no value for r <= 0.
            // Skipping the atom would make the wall vanish for it permanently
            // (F = 0 => it can never re-enter) and break energy conservation.
            on_wall_i = i < on_wall_i ? i : on_wall_i;
            continue;
        }
        if (delta > cutoff_)
            continue;

        const auto point = wall.evaluate(delta, side_, cutoff_);
        if (want_force)
            force[i] += point.force;
        u += point.energy;
    }

    // Raise before any of this launch's energy reaches the Frame: a
    // configuration with no defined wall energy must not deposit a partial one.
    if (on_wall_i < n)
    {
        ATV::md::internal::throw_steele_contact(on_wall_i, axis_, side_, wall_pos_, x[on_wall_i]);
    }

    last_u_ = u;
    f.meta.get(kEnergy) += u;
}

} // namespace ATV::cpu::md
