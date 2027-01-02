/// @file cpu/observe/potential_profile.cpp
/// @brief PotentialProfile implementation — planar Poisson \(\Psi(z)\).

#include "atomiverse/cpu/observe/potential_profile.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/observe/internal/planar_profile.h"

#include <algorithm>
#include <cmath>
#include <utility>

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace ATV::cpu
{

void PotentialProfile::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const bool missing_charge = !f.has("atoms", "charge") || f.block("atoms").unset("charge");
    const double inv_volume = internal::inverse_bin_volume(area(f) * dz_, "PotentialProfile");
    internal::PlanarBins bins(n_bins_, z_min_, z_max_, dz_);
    std::ranges::fill(q_bin_, 0.0);
    if (!missing_charge)
    {
        const StorageReal* __restrict q = std::as_const(f).span(kAtom_charge);
        const StorageReal* __restrict z = std::as_const(f).span(kAtom_z);
        for (int i = 0; i < n; ++i)
        {
            if (const auto bin = bins.index(z[i]))
                q_bin_[*bin] += static_cast<double>(q[i]);
        }
    }
    bins.check_inputs(ctx.runtime, "PotentialProfile", missing_charge);

#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, q_bin_.data(), n_bins_, MPI_DOUBLE, MPI_SUM, ctx.runtime.md.dd->cart_comm);
#endif

    const double four_pi_ke = 4.0 * units::pi * ctx.runtime.units.coulomb_constant();

    // Piecewise-constant ρ: edge field / potential, then bin-center samples.
    double E_left = 0.0;
    double psi_left = 0.0;
    for (std::size_t i = 0; i < q_bin_.size(); ++i)
    {
        q_bin_[i] *= inv_volume;
        const double rho_i = q_bin_[i];
        const double dE = four_pi_ke * rho_i * dz_;
        // E at bin center: E_left + 4π ke ρ (dz/2)
        next_field_[i] = E_left + four_pi_ke * rho_i * (0.5 * dz_);
        // Ψ at bin center: integrate E from left edge to center
        next_psi_[i] = psi_left - (E_left * (0.5 * dz_) + 0.5 * four_pi_ke * rho_i * (0.5 * dz_) * (0.5 * dz_));
        next_field_[i] = ctx.runtime.units.electric_field.inverse(next_field_[i]);
        next_psi_[i] = ctx.runtime.units.electric_potential.inverse(next_psi_[i]);
        if (!std::isfinite(rho_i) || !std::isfinite(next_field_[i]) || !std::isfinite(next_psi_[i]))
            throw std::invalid_argument("PotentialProfile: check charges and bin volume for a finite profile");
        // Advance to right edge of bin
        psi_left = psi_left - (E_left * dz_ + 0.5 * four_pi_ke * rho_i * dz_ * dz_);
        E_left += dE;
    }
    const double drop = ctx.runtime.units.electric_potential.inverse(psi_left);
    if (!std::isfinite(drop))
        throw std::invalid_argument("PotentialProfile: check charges and bin volume for a finite potential drop");

    rho_.swap(q_bin_);
    field_.swap(next_field_);
    psi_.swap(next_psi_);
    publish_drop(f, drop);
}

double PotentialProfile::area(const Frame& f)
{
    const double Lx = f.box.length(0);
    const double Ly = f.box.length(1);
    const double area = Lx * Ly;
    if (!f.box.is_orthorhombic() || !std::isfinite(area) || area <= 0.0)
    {
        throw std::invalid_argument("PotentialProfile: set frame.box to an orthorhombic box with "
                                    "finite, positive xy area");
    }
    return area;
}

void PotentialProfile::publish_drop(Frame& f, double drop)
{
    potential_drop_ = drop;

    if (!f.meta.contains(kPotentialDrop.key))
    {
        f.meta.insert(kPotentialDrop, potential_drop_);
    }
    else
    {
        f.meta.get(kPotentialDrop) = potential_drop_;
    }
}

} // namespace ATV::cpu
