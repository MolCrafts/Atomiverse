/// @file cpu/vibration/mass_weighting.cpp
/// @brief cpu::vib::MassWeighting — implementation of the mass-weighting
///        transform on the assembled numerical Hessian.

#include "atomiverse/cpu/vibration/mass_weighting.h"

#include <cmath>
#include <cstddef>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/vibration/atomic_masses.h"
#include "atomiverse/cpu/vibration/nist_constants.h"

namespace ATV::cpu::vib
{

void MassWeighting::launch(const cpu::LaunchContext& ctx)
{
    const int n = ws_->n_atoms;
    const int dim = 3 * n;
    if (ctx.step < BigInt{2} * dim)
        return; // not the finalize pass yet.

    const auto& source = ctx.runtime.units.physical();
    const auto native = units::PhysicalUnits::from_style("electronic");
    const units::Conversion length(source.length(), native.length());
    const units::Conversion hessian(source.force() / source.length(), native.force() / native.length());
    for (auto& value : ws_->r0)
        value = length(value);
    for (auto& value : ws_->hessian)
        value = hessian(value);

    // The last force pair has been consumed. Reuse its 3N scratch until
    // the diagonalizer takes it for QR, with one factor per coordinate.
    const auto* numbers = ctx.frame.span(kAtom_atomic_number).data();
    auto& weights = ws_->f_plus;
    for (int i = 0; i < n; ++i)
    {
        const double mass = mass_amu(numbers[i]);
        ws_->mass_amu[i] = mass;
        const double weight = 1.0 / std::sqrt(mass);
        const auto offset = std::size_t{3} * i;
        weights[offset] = weight;
        weights[offset + 1] = weight;
        weights[offset + 2] = weight;
    }

    // Keep the Cartesian Hessian in eV/Angstrom^2 for HessianResult.
    constexpr double unit_conv = nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2;
    for (int ic = 0; ic < dim; ++ic)
    {
        const double wi = weights[ic];
        for (int jc = 0; jc < dim; ++jc)
            ws_->hessian_mw(ic, jc) = ws_->hessian(ic, jc) * unit_conv * wi * weights[jc];
    }

    ws_->mass_weighted = true;
}

} // namespace ATV::cpu::vib
