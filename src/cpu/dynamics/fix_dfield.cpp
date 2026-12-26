/// @file cpu/dynamics/fix_dfield.cpp
#include "atomiverse/cpu/dynamics/fix_dfield.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/frame.h"

#include <stdexcept>

namespace ATV {
namespace cpu {
namespace md {

void FixDfield::launch(const cpu::LaunchContext& ctx) {
    auto& f = ctx.frame;
    if (!f.box.is_orthorhombic()) {
        throw std::runtime_error(
            "FixDfield: triclinic boxes are not supported");
    }
    auto x = f.span(kAtom_x);
    auto y = f.span(kAtom_y);
    auto z = f.span(kAtom_z);
    auto q = f.span(kAtom_charge);
    auto fx = f.span(kAtom_fx);
    auto fy = f.span(kAtom_fy);
    auto fz = f.span(kAtom_fz);
    auto img = f.span(kAtom_image);
    const int n = f.nlocal();
    const double Lx = f.box.length(0);
    const double Ly = f.box.length(1);
    const double Lz = f.box.length(2);
    const double V = f.box.volume();
    if (polarization_feedback && !(V > 0.0)) {
        throw std::runtime_error(
            "FixDfield: polarization_feedback requires a periodic cell "
            "with positive volume (E_z = D_z - 4*pi*k_e*P_z is ill-defined)");
    }

    // A uniform field couples to the itinerant dipole. Unwrap each
    // coordinate once and use the same z moment for feedback and energy.
    const double dx = ctx.runtime.units.electric_field(Dx);
    const double dy = ctx.runtime.units.electric_field(Dy);
    const double dz = ctx.runtime.units.electric_field(Dz);
    // Only z has an independent polarization readout. A zero transverse
    // field contributes neither energy nor force along that axis.
    constexpr int kRowsPerThread = 4096;
    [[maybe_unused]] const int team = device::team_for(n, kRowsPerThread);
    double mx = 0.0, my = 0.0, mz = 0.0;
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)      \
    reduction(+ : mx, my, mz)
    for (int i = 0; i < n; ++i) {
        const double qi = q[i];
        if (qi == 0.0)
            continue;
        if (dx != 0.0)
            mx += qi * (x[i] + img(i, 0) * Lx);
        if (dy != 0.0)
            my += qi * (y[i] + img(i, 1) * Ly);
        mz += qi * (z[i] + img(i, 2) * Lz);
    }
    const double Pz = (V > 0.0) ? mz / V : 0.0;

    // Maxwell field along z: foothold E ≡ D, feedback E = D - 4π k_e P.
    // D and E are in the run's electric-field unit, like FixEfield; their
    // prepared values and 4π k_e P (k_e = the run's Coulomb constant) are
    // forces per charge.
    const double k_e = ctx.runtime.units.coulomb_constant();
    const double four_pi_k = 4.0 * units::pi * k_e;
    const double ez = polarization_feedback ? dz - four_pi_k * Pz : dz;

#pragma omp parallel for simd schedule(static)                                 \
    num_threads(team) if (parallel : team > 1)
    for (int i = 0; i < n; ++i) {
        const double qi = q[i];
        if (qi == 0.0)
            continue;
        if (dx != 0.0)
            fx[i] += static_cast<AccReal>(qi * dx);
        if (dy != 0.0)
            fy[i] += static_cast<AccReal>(qi * dy);
        fz[i] += static_cast<AccReal>(qi * ez);
    }

    double U = -(dx * mx + dy * my);
    if (polarization_feedback) {
        // Constant-D electric enthalpy U_D = V E_z² / (8π k_e) with
        // E_z = D_z - 4π k_e P_z (forces per charge), so
        // F_iz = -∂U_D/∂z_i = q_i E_z exactly (KE + U_D is conserved).
        U += V * ez * ez / (8.0 * units::pi * k_e);
    } else {
        U -= dz * mz;
    }
    last_u_ = U;
    last_Pz_ = Pz;
    last_Ez_ = ctx.runtime.units.electric_field.inverse(ez);
    f.meta.get(kEnergy) += U;
}

} // namespace md
} // namespace cpu
} // namespace ATV
