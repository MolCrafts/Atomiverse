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
    mobile_ = internal::mobile_count(f, multi_rank_dd(ctx.runtime));
    const int* fixed = mobile_ ? f.span(internal::kAtomFixed).data() : nullptr;
    const StorageReal* mass = f.span(kAtom_mass);
    bool invalid = false;
    for (int i = 0; i < owned_count(ctx); ++i)
    {
        if (fixed && fixed[i])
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
    const int* fixed = mobile_ ? f.span(internal::kAtomFixed).data() : nullptr;
    const AccReal* fx = f.span(kAtom_fx);
    const AccReal* fy = f.span(kAtom_fy);
    const AccReal* fz = f.span(kAtom_fz);
    require_finite_forces(ctx, fx, fy, fz);

    if (ctx.at(ATV::minimizer::Phase::convergence_check))
    {
        double sum2 = 0;
        double max2 = 0;
        force_norms_local(fx, fy, fz, n, sum2, max2, fixed);
        double sums[] = {sum2, static_cast<double>(mobile_.value_or(n))};
        global_sum(ctx, sums, 2);
        metrics_.max_force = std::sqrt(global_max(ctx, max2));
        metrics_.rms_force = std::sqrt(sums[0] / (3 * std::max(1., sums[1])));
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
    auto* image = f.span(kAtom_image).data();
    const StorageReal* mass = f.span(kAtom_mass);
    const double impulse = alpha_ * ctx.runtime.units.velocity_impulse.scale();
    const double limit = max_step_.value_or(0);
#pragma omp parallel for schedule(static) if (n >= kParallelMinElements)
    for (int i = 0; i < n; ++i)
    {
        if (fixed && fixed[i])
            continue;
        double scale = impulse / mass[i];
        double dx = fx[i];
        double dy = fy[i];
        double dz = fz[i];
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
        f.box.wrap_into(px, py, pz, image + std::ptrdiff_t{3} * i);
        x[i] = px;
        y[i] = py;
        z[i] = pz;
    }
}
} // namespace ATV::cpu::minimizer
