/// @file src/cpu/minimize/anisotropic_cell_relax.cpp
#include "atomiverse/cpu/minimize/anisotropic_cell_relax.h"
#include "atomiverse/cpu/minimize/internal/cell_state.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/minimize/internal/step_parameters.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/global_reduce.h"

namespace ATV::cpu::minimizer
{

AnisotropicCellRelax::AnisotropicCellRelax(double P_target, double alpha) : P_target_(P_target)
{
    ATV::minimizer::internal::require_target_pressure("AnisotropicCellRelax", P_target);
    set_cell_step(alpha);
}

void AnisotropicCellRelax::set_cell_step(double alpha0, double max_scale, std::optional<double> bulk_mod)
{
    ATV::minimizer::internal::require_cell_step("AnisotropicCellRelax", alpha0, max_scale, bulk_mod);
    alpha0_ = alpha0;
    max_scale_ = max_scale;
    bulk_mod_ = bulk_mod;
}

void AnisotropicCellRelax::set_relaxed_axes(bool x, bool y, bool z)
{
    if (!x && !y && !z)
        throw std::invalid_argument("AnisotropicCellRelax: relax at least one axis");
    relaxed_axes_ = {x, y, z};
}

void AnisotropicCellRelax::build(const BuildContext& ctx)
{
    internal::require_unconstrained_cell(ctx.frame);
    pressure_ = p_residual_ = 0;
    sx_ = sy_ = sz_ = 1;
    max_disp_ = rms_disp_ = 0;
    energy_prev_ = 0;
    step_ = 0;
    has_prev_ = false;
}

void AnisotropicCellRelax::launch(const LaunchContext& ctx)
{
    // 1 eV/Å³ in the run's style unless the caller chose a modulus.
    const double bulk = bulk_mod_.value_or(ctx.runtime.units.ev_per_cubic_angstrom());
    require_finite_forces(ctx);
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const double V = f.box.volume();
    double invalid = static_cast<double>(internal::invalid_cell_state(ctx) || !f.box.is_orthorhombic());
    const auto& stress = f.meta.get(kStress);
    for (double value : stress)
    {
        if (!std::isfinite(value))
            invalid = 1;
    }
    double pressures[3]{};
    double ds[3]{};
    double residual = 0;
    for (int d = 0; d < 3; ++d)
    {
        // In the run's pressure unit (× nktv2p).
        pressures[d] = (invalid != 0.0) ? 0.0 : stress[d] / V * ctx.runtime.units.pressure.scale();
        if (relaxed_axes_[d])
        {
            const double delta = pressures[d] - P_target_;
            ds[d] = (invalid != 0.0) ? 0.0 : alpha0_ * delta / bulk;
            if (!std::isfinite(delta) || !std::isfinite(ds[d]))
                invalid = 1;
            residual = std::max(residual, std::fabs(delta));
        }
        if (!std::isfinite(pressures[d]))
            invalid = 1;
    }
    const double pressure = (pressures[0] + pressures[1] + pressures[2]) / 3;
    if (!std::isfinite(pressure))
        invalid = 1;
    // Even a masked-axis NaN is an invalid observable, not zero residual.
    // Every rank rejects before private history or coordinates are changed.
    if (global_max(ctx, invalid) != 0)
    {
        throw std::runtime_error("AnisotropicCellRelax: invalid state, "
                                 "orthorhombic cell, or pressure");
    }

    if (ctx.at(ATV::minimizer::Phase::search_direction))
    {
        pressure_ = pressure;
        p_residual_ = residual;
        sx_ = 1 + std::clamp(ds[0], -max_scale_, max_scale_);
        sy_ = 1 + std::clamp(ds[1], -max_scale_, max_scale_);
        sz_ = 1 + std::clamp(ds[2], -max_scale_, max_scale_);
        ++step_;
        return;
    }
    if (ctx.at(ATV::minimizer::Phase::line_search))
    {
        const double sx = step_ > 0 ? sx_ : 1.0;
        const double sy = step_ > 0 ? sy_ : 1.0;
        const double sz = step_ > 0 ? sz_ : 1.0;
        const double bad_scale = static_cast<const double>(!(sx > 0) || !std::isfinite(sx) || !(sy > 0) ||
                                                           !std::isfinite(sy) || !(sz > 0) || !std::isfinite(sz));
        if (global_max(ctx, bad_scale) != 0)
            throw std::runtime_error("AnisotropicCellRelax: invalid scale");
        auto x = f.span(kAtom_x);
        auto y = f.span(kAtom_y);
        auto z = f.span(kAtom_z);
        double max_disp = 0;
        double sum_d2 = 0;
        for (int i = 0; i < n; ++i)
        {
            const double dx = (sx - 1) * x[i];
            const double dy = (sy - 1) * y[i];
            const double dz = (sz - 1) * z[i];
            x[i] += dx;
            y[i] += dy;
            z[i] += dz;
            max_disp = std::max({max_disp, std::abs(dx), std::abs(dy), std::abs(dz)});
            sum_d2 += dx * dx + dy * dy + dz * dz;
        }
        if (sx != 1.0 || sy != 1.0 || sz != 1.0)
        {
            f.box.scale_diagonal(sx, sy, sz);
            ctx.runtime.md.reneighbor = true;
            if (multi_rank_dd(ctx.runtime))
                ctx.runtime.md.dd->compute_sublo_subhi(f.box);
        }
        max_disp_ = global_max(ctx, max_disp);
        double sums[2] = {sum_d2, static_cast<double>(n)};
        global_sum(ctx, sums, 2);
        rms_disp_ = std::sqrt(sums[0] / (3 * std::max(sums[1], 1.0)));
        return;
    }
    if (ctx.at(ATV::minimizer::Phase::convergence_check))
    {
        pressure_ = pressure;
        p_residual_ = residual;
        const double energy = f.meta.get(kEnergy);
        const double dE = has_prev_ ? std::fabs(energy - energy_prev_) : 1e30;
        double max_force = 0;
        double sum_f2 = 0;
        const auto fx = f.span(kAtom_fx);
        const auto fy = f.span(kAtom_fy);
        const auto fz = f.span(kAtom_fz);
        for (int i = 0; i < n; ++i)
        {
            const double f2 = fx[i] * fx[i] + fy[i] * fy[i] + fz[i] * fz[i];
            max_force = std::max(max_force, std::sqrt(f2));
            sum_f2 += f2;
        }
        max_force = global_max(ctx, max_force);
        double sums[2] = {sum_f2, static_cast<double>(n)};
        global_sum(ctx, sums, 2);
        // StressConverged judges the cell objective separately. These remain
        // atomic force [eV/Å] and actual affine displacement [Å] metrics.
        if (ConvergenceMetrics* m = ctx.runtime.loop.metrics)
        {
            m->energy = energy;
            m->max_force = max_force;
            m->rms_force = std::sqrt(sums[0] / (3 * std::max(sums[1], 1.0)));
            m->max_displacement = max_disp_;
            m->rms_displacement = rms_disp_;
            m->energy_change = dE;
            m->has_displacement = step_ > 0;
        }
        energy_prev_ = energy;
        has_prev_ = true;
    }
}

} // namespace ATV::cpu::minimizer
