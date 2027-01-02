/// @file cpu/observe/species_density_profile.cpp
/// @brief SpeciesDensityProfile implementation — per-species ρ_s(z).

#include <algorithm>

#include "atomiverse/cpu/observe/species_density_profile.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/observe/internal/planar_profile.h"

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace ATV::cpu
{

void SpeciesDensityProfile::launch(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const int n = owned_count(ctx); // ghosts would double-count owners
    const StorageReal* __restrict z = f.span(kAtom_z);
    const int* __restrict type = f.span(kAtom_type);

    const double volume = f.box.length(0) * f.box.length(1) * dz_;
    const double inv_vol = internal::inverse_bin_volume(volume, "SpeciesDensityProfile");
    internal::PlanarBins bins(n_bins_, z_min_, z_max_, dz_);
    const std::size_t ns = types_.size();
    const auto nb = static_cast<std::size_t>(n_bins_);
    std::ranges::fill(next_density_, 0.0);
    std::ranges::fill(next_counts_, 0);

    for (int i = 0; i < n; ++i)
    {
        const int ti = type[i];
        for (std::size_t s = 0; s < ns; ++s)
        {
            if (ti != types_[s])
                continue;
            if (const auto bin = bins.index(z[i]))
            {
                next_density_[s * nb + *bin] += 1.0;
                ++next_counts_[s];
            }
            break; // one species per type; types are exclusive
        }
    }

    bins.check_coordinates(ctx.runtime, "SpeciesDensityProfile");

#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
    {
        MPI_Allreduce(MPI_IN_PLACE, next_density_.data(), static_cast<int>(next_density_.size()), MPI_DOUBLE, MPI_SUM,
                      ctx.runtime.md.dd->cart_comm);
        MPI_Allreduce(MPI_IN_PLACE, next_counts_.data(), static_cast<int>(ns), MPI_LONG, MPI_SUM,
                      ctx.runtime.md.dd->cart_comm);
    }
#endif

    for (std::size_t c = 0; c < next_density_.size(); ++c)
    {
        next_density_[c] *= inv_vol;
        if (!std::isfinite(mean_sum_[c] + next_density_[c]))
            throw std::invalid_argument("SpeciesDensityProfile: increase the bin volume for finite densities");
    }
    counts_.swap(next_counts_);
    for (std::size_t c = 0; c < density_.size(); ++c)
    {
        density_[c] = next_density_[c];
        mean_sum_[c] += density_[c];
    }
    ++n_samples_;
}

} // namespace ATV::cpu
