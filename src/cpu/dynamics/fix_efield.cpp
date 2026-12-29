/// @file src/cpu/dynamics/fix_efield.cpp
/// @brief Force and energy of charges in a constant uniform field.
#include "atomiverse/cpu/dynamics/fix_efield.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"

#include <utility>

namespace ATV::cpu::md
{

void FixEfield::launch(const cpu::LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const int n = owned_count(ctx);

    const double ex = field_units_(Ex_);
    const double ey = field_units_(Ey_);
    const double ez = field_units_(Ez_);

    // Unwrapped coordinates r^u = r + H n with H's columns the lattice vectors
    // (orthorhombic and triclinic alike).
    const auto& h = f.box.cell();
    const double h00 = h(0, 0);
    const double h01 = h(0, 1);
    const double h02 = h(0, 2);
    const double h10 = h(1, 0);
    const double h11 = h(1, 1);
    const double h12 = h(1, 2);
    const double h20 = h(2, 0);
    const double h21 = h(2, 1);
    const double h22 = h(2, 2);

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
        const double fxi = qi * ex;
        const double fyi = qi * ey;
        const double fzi = qi * ez;
        if (want_force)
        {
            fx[i] += fxi;
            fy[i] += fyi;
            fz[i] += fzi;
        }
        // r^u = r + H n; the image column is Fixed3 int8.
        const ImageInt* flags = image + 3 * static_cast<std::ptrdiff_t>(i);
        const auto n0 = static_cast<double>(flags[0]);
        const auto n1 = static_cast<double>(flags[1]);
        const auto n2 = static_cast<double>(flags[2]);
        const double xu = static_cast<double>(x[i]) + h00 * n0 + h01 * n1 + h02 * n2;
        const double yu = static_cast<double>(y[i]) + h10 * n0 + h11 * n1 + h12 * n2;
        const double zu = static_cast<double>(z[i]) + h20 * n0 + h21 * n1 + h22 * n2;
        // U += -F · r^u (energy unit = force · length)
        u -= fxi * xu + fyi * yu + fzi * zu;
    }

    last_u_ = u;
    f.meta.get(kEnergy) += u;
}

void FixEfield::subtract_drive_force(const cpu::LaunchContext& ctx, int n, double* fx, double* fy, double* fz) const
{
    const StorageReal* q = std::as_const(ctx.frame).span(kAtom_charge).data();
    const double ex = field_units_(Ex_);
    const double ey = field_units_(Ey_);
    const double ez = field_units_(Ez_);
    for (int i = 0; i < n; ++i)
    {
        const auto qi = static_cast<double>(q[i]);
        fx[i] -= qi * ex;
        fy[i] -= qi * ey;
        fz[i] -= qi * ez;
    }
}

} // namespace ATV::cpu::md
