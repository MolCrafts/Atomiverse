#include "atomiverse/cpu/minimize/sd.h"

#include "atomiverse/cpu/minimize/global_reduce.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::minimizer
{

SteepestDescent::SteepestDescent(double alpha, std::optional<double> max_step) : alpha_(alpha), max_step_(max_step)
{
    if (!std::isfinite(alpha) || alpha <= 0)
        throw std::invalid_argument("SteepestDescent requires finite positive alpha");
    if (max_step && (!std::isfinite(*max_step) || *max_step <= 0))
        throw std::invalid_argument("SteepestDescent requires finite positive max_step or no limit");
}

void SteepestDescent::build(const BuildContext& ctx)
{
    auto& f = ctx.frame;
    mask_.build(ctx.frame, ctx.runtime.mpi_size > 1 || multi_rank_dd(ctx.runtime));
    mask_.require_independent_wrapping(f);
    const auto* axes = mask_.data();
    const StorageReal* mass = f.span(kAtom_mass);
    bool invalid = false;
    for (int i = 0; i < owned_count(ctx); ++i)
    {
        if (axes && axes[i] == 7)
            continue;
        if (!std::isfinite(mass[i]) || mass[i] <= 0)
        {
            invalid = true;
            break;
        }
    }
    const LaunchContext reduction{ctx.runtime, ctx.frame, 0, 0};
    if (global_max(reduction, static_cast<double>(invalid)) != 0)
        throw std::invalid_argument("Set finite positive atoms.mass for every mobile atom");
    measured_ = false;
    metrics_ = {};
}

void SteepestDescent::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const auto* axes = mask_.data();
    const AccReal* fx = f.span(kAtom_fx);
    const AccReal* fy = f.span(kAtom_fy);
    const AccReal* fz = f.span(kAtom_fz);
    require_finite_forces(ctx, fx, fy, fz);

    if (ctx.at(ATV::minimizer::Phase::convergence_check))
    {
        double sum2 = 0;
        double max2 = 0;
        force_norms_local(fx, fy, fz, n, sum2, max2, nullptr, axes);
        double sums[] = {sum2, static_cast<double>(mask_.free_count(n))};
        global_sum(ctx, sums, 2);
        metrics_.max_force = std::sqrt(global_max(ctx, max2));
        metrics_.rms_force = std::sqrt(sums[0] / std::max(1., sums[1]));
        const double energy = f.meta.get(kEnergy);
        metrics_.energy_change = measured_ ? std::abs(energy - metrics_.energy) : 1e30;
        metrics_.energy = energy;
        measured_ = true;
        if (ctx.runtime.loop.metrics)
            *ctx.runtime.loop.metrics = metrics_;
        return;
    }
    if (!ctx.at(ATV::minimizer::Phase::search_direction))
        return;

    StorageReal* x = f.span(kAtom_x);
    StorageReal* y = f.span(kAtom_y);
    StorageReal* z = f.span(kAtom_z);
    bool have_images = !f.block("atoms").unset("image");
    auto* image = f.span(kAtom_image).data();
    const StorageReal* mass = f.span(kAtom_mass);
    const double impulse = alpha_ * ctx.runtime.units.velocity_impulse.scale();
    const double limit = max_step_.value_or(0);
#pragma omp parallel for schedule(static) reduction(|| : have_images) if (n >= kParallelMinElements)
    for (int i = 0; i < n; ++i)
    {
        const int bits = axes ? axes[i] : 0;
        if (bits == 7)
            continue;
        double scale = impulse / mass[i];
        auto [dx, dy, dz] = cpu::internal::SearchAxes::project(bits, fx[i], fy[i], fz[i]);
        if (limit > 0)
        {
            // Bound the largest component before forming the displacement.
            // Even finite components can have an unrepresentable norm.
            const double peak = std::max({std::abs(dx), std::abs(dy), std::abs(dz)});
            if (peak > 0)
            {
                const double u = dx / peak;
                const double v = dy / peak;
                const double w = dz / peak;
                const double cap = limit / std::sqrt(u * u + v * v + w * w);
                if (scale > cap / peak)
                {
                    dx = u;
                    dy = v;
                    dz = w;
                    scale = cap;
                }
            }
            else
            {
                scale = 0;
            }
        }
        double px = x[i] + scale * dx;
        double py = y[i] + scale * dy;
        double pz = z[i] + scale * dz;
        auto* row = image + std::ptrdiff_t{3} * i;
        // A strictly interior orthorhombic step has zero lattice translation.
        // Leave faces (including signed zero) and coupled cells to Box.
        const bool interior = f.box.is_orthorhombic() && px > 0 && px < f.box.length(0) && py > 0 &&
                              py < f.box.length(1) && pz > 0 && pz < f.box.length(2);
        if (!interior)
        {
            ImageInt next[3] = {row[0], row[1], row[2]};
            f.box.wrap_into(px, py, pz, next);
            for (int d = 0; d < 3; ++d)
            {
                if (!(bits & (1 << d)))
                    row[d] = next[d];
            }
        }
        if (!(bits & 1))
            x[i] = px;
        if (!(bits & 2))
            y[i] = py;
        if (!(bits & 4))
            z[i] = pz;
        have_images = have_images || row[0] != 0 || row[1] != 0 || row[2] != 0;
    }
    if (!have_images)
        f.block("atoms").mark_unset("image");
}
} // namespace ATV::cpu::minimizer
