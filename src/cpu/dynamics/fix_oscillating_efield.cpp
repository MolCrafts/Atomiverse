/// @file src/cpu/dynamics/fix_oscillating_efield.cpp
#include "atomiverse/cpu/dynamics/fix_oscillating_efield.h"

#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"

namespace ATV {
namespace cpu {
namespace md {

void FixOscillatingEfield::launch(const cpu::LaunchContext& ctx) {
    if (!std::isfinite(period) || period <= 0 || !std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument(
            "FixOscillatingEfield: period and dt must be finite and positive");
    if (!std::isfinite(Ex0) || !std::isfinite(Ey0) || !std::isfinite(Ez0)
        || !std::isfinite(phase))
        throw std::invalid_argument(
            "FixOscillatingEfield: amplitudes and phase must be finite");

    auto& f = ctx.frame;
    const int n = owned_count(ctx);

    // Verlet increments the driver counter after dispatch. The coordinates
    // at force and post_force have already advanced, except during setup.
    const bool advanced = !ctx.runtime.exec.initializing_forces
                          && (ctx.at(ATV::md::Phase::force)
                              || ctx.at(ATV::md::Phase::post_force));
    const double oscillation = std::cos(omega_t(ctx.step + advanced));
    last_Ex_ = Ex0 * oscillation;
    last_Ey_ = Ey0 * oscillation;
    last_Ez_ = Ez0 * oscillation;
    const double force_ex = field_units_(last_Ex_);
    const double force_ey = field_units_(last_Ey_);
    const double force_ez = field_units_(last_Ez_);

    // Unwrapped energy needs orthorhombic image · L (LAMMPS domain->unmap).
    if (!f.box.is_orthorhombic()) {
        throw std::runtime_error(
            "FixOscillatingEfield: triclinic boxes are not supported in this "
            "foothold (need orthorhombic image unwrap)");
    }
    const double lx = f.box.length(0);
    const double ly = f.box.length(1);
    const double lz = f.box.length(2);

    const StorageReal* __restrict q = f.span(kAtom_charge);
    const StorageReal* __restrict x = f.span(kAtom_x);
    const StorageReal* __restrict y = f.span(kAtom_y);
    const StorageReal* __restrict z = f.span(kAtom_z);
    const auto image = f.span(kAtom_image);
    AccReal* __restrict fx = f.span(kAtom_fx);
    AccReal* __restrict fy = f.span(kAtom_fy);
    AccReal* __restrict fz = f.span(kAtom_fz);

    double u = 0.0;
    const bool want_force = ctx.forces_requested;

#pragma omp parallel for reduction(+ : u) schedule(static)
    for (int i = 0; i < n; ++i) {
        const double qi = static_cast<double>(q[i]);
        const double fxi = qi * force_ex;
        const double fyi = qi * force_ey;
        const double fzi = qi * force_ez;
        if (want_force) {
            fx[i] += fxi;
            fy[i] += fyi;
            fz[i] += fzi;
        }
        const double xu =
            static_cast<double>(x[i]) + static_cast<double>(image(i, 0)) * lx;
        const double yu =
            static_cast<double>(y[i]) + static_cast<double>(image(i, 1)) * ly;
        const double zu =
            static_cast<double>(z[i]) + static_cast<double>(image(i, 2)) * lz;
        // U += -F · r^u  (constant-path formula at frozen E(t))
        u -= fxi * xu + fyi * yu + fzi * zu;
    }

    last_u_ = u;
    f.meta.get(kEnergy) += u;
}

} // namespace md
} // namespace cpu
} // namespace ATV
