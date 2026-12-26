/// @file cpu/dynamics/fix_dfield.cpp
#include "atomiverse/cpu/dynamics/fix_dfield.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/dfield.h"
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
    const ATV::internal::DisplacementField field(ctx.runtime.units, Dx, Dy, Dz,
                                                 polarization_feedback);
    const double dx = field.x, dy = field.y;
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
        if (dx != 0.0) {
            mx += qi * (x[i] + img(i, 0) * Lx);
            fx[i] += static_cast<AccReal>(qi * dx);
        }
        if (dy != 0.0) {
            my += qi * (y[i] + img(i, 1) * Ly);
            fy[i] += static_cast<AccReal>(qi * dy);
        }
        mz += qi * (z[i] + img(i, 2) * Lz);
        if (!polarization_feedback)
            fz[i] += static_cast<AccReal>(qi * field.z);
    }
    const auto sample = field.evaluate(mx, my, mz, V);

    // Only the feedback force along z needs the completed reduction.
    if (polarization_feedback) {
#pragma omp parallel for simd schedule(static)                                 \
    num_threads(team) if (parallel : team > 1)
        for (int i = 0; i < n; ++i) {
            const double qi = q[i];
            if (qi != 0.0)
                fz[i] += static_cast<AccReal>(qi * sample.ez);
        }
    }

    last_u_ = sample.energy;
    last_Pz_ = sample.pz;
    last_Ez_ = sample.reported_ez;
    f.meta.get(kEnergy) += sample.energy;
}

} // namespace md
} // namespace cpu
} // namespace ATV
