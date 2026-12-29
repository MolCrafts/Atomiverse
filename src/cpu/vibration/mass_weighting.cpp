/// @file cpu/vibration/mass_weighting.cpp
/// @brief cpu::vib::MassWeighting — implementation of the mass-weighting
///        transform on the assembled numerical Hessian.

#include "atomiverse/cpu/vibration/mass_weighting.h"

#include <cmath>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/vibration/atomic_masses.h"
#include "atomiverse/cpu/vibration/nist_constants.h"

namespace ATV::cpu::vib
{

void MassWeighting::launch(const cpu::LaunchContext& ctx)
{
    const int n = ws_->n_atoms;
    const int dim = ws_->dimension();
    if (ctx.step < ws_->final_step())
        return; // not the finalize pass yet.

    const auto& source = ctx.runtime.units.physical();
    const auto native = units::PhysicalUnits::from_style("electronic");
    const units::Conversion length(source.length(), native.length());
    const units::Conversion hessian(source.force() / source.length(), native.force() / native.length());
    for (auto& value : ws_->r0)
        value = length(value);
    for (auto& value : ws_->hessian)
        value = hessian(value);

    // Fetch IUPAC-2013 atomic masses from each atom's atomic number.
    // mass_amu() throws on an unsupported element (no fallback).
    // Hoisted once before the loop -- the 13.7x rule.
    const int* __restrict sp_type = ctx.frame.span(kAtom_atomic_number);
    for (int i = 0; i < n; ++i)
        ws_->mass_amu[i] = vib::mass_amu(sp_type[i]);

    // Per-atom inverse-sqrt mass (`mass**-.5`).
    auto& inv_sqrt_m = ws_->inv_sqrt_mass;
    for (int i = 0; i < n; ++i)
        inv_sqrt_m[i] = 1.0 / std::sqrt(ws_->mass_amu[i]);

    // eV/Angstrom^2 -> Hartree/Bohr^2, then divide by sqrt(m_i m_j).
    // Index c maps to atom c/3, axis c%3, so the per-coordinate mass is
    // inv_sqrt_m[c/3]. The result lands in `hessian_mw`; `hessian` (eV/Angstrom^2) is left untouched,
    // because HessianResult reports it.
    constexpr double unit_conv = nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2;
    for (int ic = 0; ic < dim; ++ic)
    {
        const double wi = inv_sqrt_m[ws_->coordinate(ic) / 3];
        for (int jc = 0; jc < dim; ++jc)
        {
            const double wj = inv_sqrt_m[ws_->coordinate(jc) / 3];
            const double weighted = ws_->hessian(ic, jc) * unit_conv * wi * wj;
            if (!std::isfinite(weighted))
                throw std::runtime_error("Hessian: nonfinite mass-weighted curvature");
            ws_->hessian_mw(ic, jc) = weighted;
        }
    }

    ws_->mass_weighted = true;
}

} // namespace ATV::cpu::vib
