/// @file cpu/dynamics/fix_dfield.cpp
#include "atomiverse/cpu/dynamics/fix_dfield.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/frame.h"

#include <stdexcept>
#include <utility>

namespace ATV::cpu::md
{

void FixDfield::launch(const cpu::LaunchContext& ctx)
{
    auto& f = ctx.frame;
    if (!f.box.is_orthorhombic())
    {
        throw std::runtime_error("FixDfield: triclinic boxes are not supported");
    }
    StorageReal* x = f.span(kAtom_x);
    StorageReal* y = f.span(kAtom_y);
    StorageReal* z = f.span(kAtom_z);
    const StorageReal* q = std::as_const(f).span(kAtom_charge);
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);
    const ImageInt* img = f.span(kAtom_image);
    const int n = f.nlocal();
    const double Lx = f.box.length(0);
    const double Ly = f.box.length(1);
    const double Lz = f.box.length(2);
    const double V = f.box.volume();
    if (polarization_feedback_ && !(V > 0.0))
    {
        throw std::runtime_error("FixDfield: polarization_feedback requires a periodic cell "
                                 "with positive volume (E_z = D_z - 4*pi*k_e*P_z is ill-defined)");
    }

    // A uniform field couples to the itinerant dipole. Unwrap each
    // coordinate once and use the same z moment for feedback and energy.
    const ATV::internal::DisplacementField field(ctx.runtime.units, Dx_, Dy_, Dz_, polarization_feedback_);
    // Only z has an independent polarization readout. A zero transverse
    // field contributes neither energy nor force along that axis.
    constexpr int kRowsPerThread = 4096;
    [[maybe_unused]] const int team = device::team_for(n, kRowsPerThread);
    double mx = 0.0;
    double my = 0.0;
    double mz = 0.0;
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1) reduction(+ : mx, my, mz)
    for (int i = 0; i < n; ++i)
    {
        const double qi = q[i];
        if (qi == 0.0)
            continue;
        const ImageInt* flags = img + 3 * static_cast<std::ptrdiff_t>(i);
        if (field.x != 0.0)
        {
            mx += qi * (x[i] + flags[0] * Lx);
            fx[i] += static_cast<AccReal>(qi * field.x);
        }
        if (field.y != 0.0)
        {
            my += qi * (y[i] + flags[1] * Ly);
            fy[i] += static_cast<AccReal>(qi * field.y);
        }
        mz += qi * (z[i] + flags[2] * Lz);
        if (!polarization_feedback_)
            fz[i] += static_cast<AccReal>(qi * field.z);
    }
    last_ = field.evaluate(mx, my, mz, V);

    // Only the feedback force along z needs the completed reduction.
    if (polarization_feedback_)
    {
#pragma omp parallel for simd schedule(static) num_threads(team) if (parallel : team > 1)
        for (int i = 0; i < n; ++i)
        {
            const double qi = q[i];
            if (qi != 0.0)
                fz[i] += static_cast<AccReal>(qi * last_.ez);
        }
    }

    f.meta.get(kEnergy) += last_.energy;
}

} // namespace ATV::cpu::md
