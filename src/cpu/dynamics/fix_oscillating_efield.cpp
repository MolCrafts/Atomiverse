/// @file src/cpu/dynamics/fix_oscillating_efield.cpp
#include "atomiverse/cpu/dynamics/fix_oscillating_efield.h"

#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/oscillating_efield.h"
#include "atomiverse/cpu/component/owned_range.h"

namespace ATV::cpu::md
{

void FixOscillatingEfield::launch(const cpu::LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const int n = owned_count(ctx);

    const bool advanced = ATV::md::internal::field_after_drift(ctx.stage, ctx.runtime.exec.initializing_forces);
    const double t = ctx.runtime.md.clock.time_at(ctx.step + static_cast<BigInt>(advanced), timestep_);
    const double oscillation = std::cos(2.0 * M_PI * t / period_ + phase_);
    last_Ex_ = Ex0_ * oscillation;
    last_Ey_ = Ey0_ * oscillation;
    last_Ez_ = Ez0_ * oscillation;
    const auto& field_units = ctx.runtime.units.electric_field;
    const double force_ex = field_units(last_Ex_);
    const double force_ey = field_units(last_Ey_);
    const double force_ez = field_units(last_Ez_);

    // Unwrapped energy needs orthorhombic image · L.
    if (!f.box.is_orthorhombic())
    {
        throw std::runtime_error("FixOscillatingEfield: triclinic boxes are not supported in this "
                                 "foothold (need orthorhombic image unwrap)");
    }
    const double lx = f.box.length(0);
    const double ly = f.box.length(1);
    const double lz = f.box.length(2);

    const StorageReal* __restrict q = std::as_const(f).span(kAtom_charge);
    const StorageReal* __restrict x = f.span(kAtom_x);
    const StorageReal* __restrict y = f.span(kAtom_y);
    const StorageReal* __restrict z = f.span(kAtom_z);
    const ImageInt* image = std::as_const(f).span(kAtom_image);
    AccReal* __restrict fx = f.span(kAtom_fx);
    AccReal* __restrict fy = f.span(kAtom_fy);
    AccReal* __restrict fz = f.span(kAtom_fz);

    double u = 0.0;
    const bool want_force = ctx.forces_requested;

#pragma omp parallel for reduction(+ : u) schedule(static)
    for (int i = 0; i < n; ++i)
    {
        const auto qi = static_cast<double>(q[i]);
        const double fxi = qi * force_ex;
        const double fyi = qi * force_ey;
        const double fzi = qi * force_ez;
        if (want_force)
        {
            fx[i] += fxi;
            fy[i] += fyi;
            fz[i] += fzi;
        }
        const ImageInt* flags = image + 3 * static_cast<std::ptrdiff_t>(i);
        const double xu = static_cast<double>(x[i]) + static_cast<double>(flags[0]) * lx;
        const double yu = static_cast<double>(y[i]) + static_cast<double>(flags[1]) * ly;
        const double zu = static_cast<double>(z[i]) + static_cast<double>(flags[2]) * lz;
        // U += -F · r^u  (constant-path formula at frozen E(t))
        u -= fxi * xu + fyi * yu + fzi * zu;
    }

    last_u_ = u;
    f.meta.get(kEnergy) += u;
}

} // namespace ATV::cpu::md
