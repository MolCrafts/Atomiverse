/// @file cpu/observe/internal/planar_profile.h
/// @brief Shared checks for planar charge and number densities.
#pragma once

#include "atomiverse/cpu/component/owned_range.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

namespace ATV::cpu::internal
{

inline double inverse_bin_volume(double volume, const char* observer)
{
    if (!(volume > 0) || !std::isfinite(volume) || !std::isfinite(1.0 / volume))
    {
        throw std::invalid_argument(std::string(observer) +
                                    ": set frame.box and the bin width for a finite, positive bin volume "
                                    "with a finite reciprocal");
    }
    return 1.0 / volume;
}

/// Bin one sample. Defer the coordinate error until every rank finishes its local histogram.
class PlanarBins
{
  public:
    PlanarBins(int count, double lower, double upper, double width)
        : count_(count), lower_(lower), upper_(upper), width_(width)
    {
    }

    std::optional<std::size_t> index(double z)
    {
        if (!std::isfinite(z))
        {
            invalid_ = true;
            return std::nullopt;
        }
        if (z < lower_ || z >= upper_)
            return std::nullopt;
        // Rounding can put a point just below the upper edge in bin count_.
        return static_cast<std::size_t>(std::min((z - lower_) / width_, static_cast<double>(count_ - 1)));
    }

    /// Reject incomplete input on all spatial ranks before the histogram reduction.
    void check_inputs(const Context& ctx, const char* observer, bool missing_charge = false) const
    {
        bool errors[] = {invalid_, missing_charge};
#ifdef ATV_HAS_MPI
        if (multi_rank_dd(ctx))
            MPI_Allreduce(MPI_IN_PLACE, errors, 2, MPI_C_BOOL, MPI_LOR, ctx.md.dd->cart_comm);
#else
        (void)ctx;
#endif
        if (errors[1])
            throw std::invalid_argument(std::string(observer) + ": supply atoms.charge for every atom");
        if (errors[0])
            throw std::invalid_argument(std::string(observer) + ": supply finite z coordinates for sampled atoms");
    }

  private:
    int count_;
    double lower_, upper_, width_;
    bool invalid_ = false;
};

} // namespace ATV::cpu::internal
