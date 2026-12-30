/// @file src/cpu/minimize/triclinic_cell_relax.cpp
#include "atomiverse/cpu/minimize/triclinic_cell_relax.h"
#include "atomiverse/cpu/minimize/internal/cell_state.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::minimizer
{

TriclinicCellRelax::TriclinicCellRelax(double alpha0, double max_strain, std::optional<double> bulk_mod)
    : TriclinicCellRelax(StressTarget{}, alpha0, max_strain, bulk_mod)
{
}

TriclinicCellRelax::TriclinicCellRelax(StressTarget target, double alpha0, double max_strain,
                                       std::optional<double> bulk_mod)
    : alpha0_(alpha0), max_strain_(max_strain), bulk_mod_(bulk_mod), target_(target)
{
    if (!(alpha0 > 0.0) || !std::isfinite(alpha0))
        throw std::invalid_argument("TriclinicCellRelax: alpha0 must be finite and > 0");
    if (!(max_strain > 0.0) || !std::isfinite(max_strain))
        throw std::invalid_argument("TriclinicCellRelax: max_strain must be finite and > 0");
    if (bulk_mod && (!(*bulk_mod > 0.0) || !std::isfinite(*bulk_mod)))
        throw std::invalid_argument("TriclinicCellRelax: bulk_mod must be finite and > 0");
}

void TriclinicCellRelax::build(const BuildContext& ctx)
{
    internal::require_unconstrained_cell(ctx.frame);
    strain_ = residual_ = max_disp_ = rms_disp_ = 0;
    energy_prev_ = 0;
    step_ = 0;
    has_prev_ = false;
    increment_ = Mat3::zeros();
}

void TriclinicCellRelax::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    require_finite_forces(ctx);
    const auto r = target_.residual(f.meta.get(kStress), f.box.volume(), ctx.runtime.units.pressure.scale());
    const bool apply = ctx.at(ATV::minimizer::Phase::line_search);
    // Bound each transformed coordinate by (1 + 3 max|eps|) max|x|
    // before storing any atom, including for single-precision columns.
    const double limit = std::numeric_limits<StorageReal>::max() / (apply ? 1 + 3 * strain_ : 1);
    if (global_max(ctx, static_cast<double>(internal::invalid_cell_state(ctx, limit) || !r.finite())) != 0)
        throw std::runtime_error("TriclinicCellRelax: invalid cell state or stress");

    if (ctx.at(ATV::minimizer::Phase::search_direction))
    {
        const double bulk = bulk_mod_.value_or(ctx.runtime.units.ev_per_cubic_angstrom());
        // W_xy is conjugate to engineering shear gamma_xy = 2 eps_xy.
        // Split it between symmetric entries before capping each entry.
        MetaF64x6 e{};
        double peak = 0;
        bool invalid = false;
        for (std::size_t k = 0; k < e.size(); ++k)
        {
            if (!target_.values()[k])
                continue;
            const double entry = (k < 3 ? alpha0_ : 0.5 * alpha0_) * r.errors[k] / bulk;
            invalid |= !std::isfinite(entry);
            e[k] = std::clamp(entry, -max_strain_, max_strain_);
            peak = std::max(peak, std::abs(e[k]));
        }
        Mat3 increment = Mat3::diagonal(e[0], e[1], e[2]);
        increment(0, 1) = increment(1, 0) = e[3];
        increment(0, 2) = increment(2, 0) = e[4];
        increment(1, 2) = increment(2, 1) = e[5];
        const Mat3 a = Mat3::identity() + increment;
        // Sylvester's criterion excludes even a two-axis inversion.
        const double det = a.det();
        if (global_max(ctx, static_cast<double>(invalid || !(a(0, 0) > 0) || !(a(0, 0) * a(1, 1) > e[3] * e[3]) ||
                                                !(det > 0) || !std::isfinite(det))) != 0)
            throw std::runtime_error("TriclinicCellRelax: deformation must be finite and positive definite");
        increment_ = std::move(increment);
        strain_ = peak;
        residual_ = r.peak;
        ++step_;
        return;
    }

    if (apply && step_ > 0)
    {
        max_disp_ = rms_disp_ = 0;
        if (strain_ == 0)
            return;
        // Compute (I + eps)r as r + eps*r. Round the large coordinate
        // only once per step so opposite springs stay balanced. Apply
        // the same split to H to keep periodic images consistent.
        const Mat3& eps = increment_;
        const Mat3 next = f.box.cell() + eps * f.box.cell();
        const double det = next.det();
        if (!std::isfinite(det) || det == 0 || std::signbit(det) != std::signbit(f.box.cell().det()))
            throw std::runtime_error("TriclinicCellRelax: invalid trial cell");
        f.box.set_cell(next);
        ctx.runtime.md.reneighbor = true;
        if (multi_rank_dd(ctx.runtime))
            ctx.runtime.md.dd->compute_sublo_subhi(f.box);
        const int n = owned_count(ctx);
        auto* __restrict x = f.span(kAtom_x).data();
        auto* __restrict y = f.span(kAtom_y).data();
        auto* __restrict z = f.span(kAtom_z).data();
        const int team = device::team_for(n, 4096);
        double peak = 0;
        double sum = 0;
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1) reduction(max : peak) reduction(+ : sum)
        for (int i = 0; i < n; ++i)
        {
            const double rx = x[i];
            const double ry = y[i];
            const double rz = z[i];
            x[i] = rx + (eps(0, 0) * rx + eps(0, 1) * ry + eps(0, 2) * rz);
            y[i] = ry + (eps(1, 0) * rx + eps(1, 1) * ry + eps(1, 2) * rz);
            z[i] = rz + (eps(2, 0) * rx + eps(2, 1) * ry + eps(2, 2) * rz);
            const double dx = x[i] - rx;
            const double dy = y[i] - ry;
            const double dz = z[i] - rz;
            peak = std::max({peak, std::abs(dx), std::abs(dy), std::abs(dz)});
            sum += dx * dx + dy * dy + dz * dz;
        }
        max_disp_ = global_max(ctx, peak);
        double sums[2] = {sum, static_cast<double>(n)};
        global_sum(ctx, sums, 2);
        rms_disp_ = std::sqrt(sums[0] / (3 * std::max(sums[1], 1.0)));
        return;
    }

    if (ctx.at(ATV::minimizer::Phase::convergence_check))
    {
        residual_ = r.peak;
        internal::publish_cell_metrics(ctx, max_disp_, rms_disp_, step_ > 0, energy_prev_, has_prev_);
    }
}
} // namespace ATV::cpu::minimizer
