/// @file src/cpu/minimize/triclinic_cell_relax.cpp
#include "atomiverse/cpu/minimize/triclinic_cell_relax.h"
#include "atomiverse/cpu/minimize/global_reduce.h"
#include "atomiverse/cpu/minimize/internal/cell_state.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV {
namespace cpu {
namespace minimizer {

TriclinicCellRelax::TriclinicCellRelax(double alpha, double bulk)
    : alpha0(alpha), bulk_mod(bulk) {
    if (!(alpha0 > 0.0) || !(bulk_mod > 0.0 || bulk_mod == units::kStyleDefault)
        || !std::isfinite(alpha0) || !std::isfinite(bulk_mod))
        throw std::invalid_argument("TriclinicCellRelax: invalid parameters");
}

void TriclinicCellRelax::build(const BuildContext& ctx) {
    internal::require_unconstrained_cell(ctx.frame);
    residual_ = 0;
    energy_prev_ = 0;
    step_ = 0;
    has_prev_ = false;
    eps_ = Mat3::zeros();
}

void TriclinicCellRelax::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const double V = f.box.volume();
    require_finite_forces(ctx);
    const double bulk = units::resolve_style_default(
        bulk_mod, ctx.runtime.units.ev_per_cubic_angstrom());
    const auto& s = f.meta.get(kStress);
    bool invalid = internal::invalid_cell_state(ctx) || !(bulk > 0)
                   || !std::isfinite(bulk) || !(alpha0 > 0)
                   || !std::isfinite(alpha0) || !(max_strain > 0)
                   || !std::isfinite(max_strain);
    for (double value : s)
        invalid |= !std::isfinite(value);
    if (global_max(ctx, invalid) != 0)
        throw std::runtime_error(
            "TriclinicCellRelax: invalid parameters or cell state");

    if (ctx.at(ATV::minimizer::Phase::search_direction)) {
        // Convert extensive virial to the pressure unit of the bulk modulus.
        const double invVB =
            alpha0 * ctx.runtime.units.pressure.scale() / (bulk * V);
        // A NaN must never turn into a finite strain at the cap.
        const auto clamp = [&](double e) {
            invalid |= !std::isfinite(e);
            return std::clamp(e, -max_strain, max_strain);
        };
        Mat3 strain;
        // Full symmetric strain from Voigt
        strain(0, 0) = clamp(invVB * s[0]);
        strain(1, 1) = clamp(invVB * s[1]);
        strain(2, 2) = clamp(invVB * s[2]);
        const double exy = clamp(0.5 * invVB * s[3]);
        const double exz = clamp(0.5 * invVB * s[4]);
        const double eyz = clamp(0.5 * invVB * s[5]);
        strain(0, 1) = strain(1, 0) = exy;
        strain(0, 2) = strain(2, 0) = exz;
        strain(1, 2) = strain(2, 1) = eyz;
        if (global_max(ctx, invalid) != 0)
            throw std::runtime_error("TriclinicCellRelax: nonfinite strain");
        eps_ = strain;
        residual_ = 0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                residual_ = std::max(residual_, std::fabs(eps_(a, b)));
        ++step_;
        return;
    }

    if (ctx.at(ATV::minimizer::Phase::line_search) && step_ > 0) {
        // h' = (I+ε) h ; r' = (I+ε) r
        const Mat3 Ipe = Mat3::identity() + eps_;
        const Mat3 hnew = Ipe * f.box.cell();
        const double volume = hnew.det();
        if (global_max(ctx, !(volume > 0) || !std::isfinite(volume)) != 0)
            throw std::runtime_error(
                "TriclinicCellRelax: invalid candidate volume");
        f.box.set_cell(hnew);
        const int n = owned_count(ctx);
        auto* __restrict x = f.span(kAtom_x).data();
        auto* __restrict y = f.span(kAtom_y).data();
        auto* __restrict z = f.span(kAtom_z).data();
        const int team = device::team_for(n, 4096);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
        for (int i = 0; i < n; ++i) {
            const double rx = x[i], ry = y[i], rz = z[i];
            x[i] = Ipe(0, 0) * rx + Ipe(0, 1) * ry + Ipe(0, 2) * rz;
            y[i] = Ipe(1, 0) * rx + Ipe(1, 1) * ry + Ipe(1, 2) * rz;
            z[i] = Ipe(2, 0) * rx + Ipe(2, 1) * ry + Ipe(2, 2) * rz;
        }
        return;
    }

    if (ctx.at(ATV::minimizer::Phase::convergence_check)) {
        const double energy = f.meta.get(kEnergy);
        if (ConvergenceMetrics* m = ctx.runtime.loop.metrics) {
            m->energy = energy;
            m->max_force = residual_;
            m->rms_force = residual_;
            m->max_displacement = residual_;
            m->rms_displacement = residual_;
            m->energy_change =
                has_prev_ ? std::fabs(energy - energy_prev_) : 1e30;
            m->has_displacement = has_prev_;
        }
        energy_prev_ = energy;
        has_prev_ = true;
    }
}

} // namespace minimizer
} // namespace cpu
} // namespace ATV
