#pragma once

#include <cfloat>
#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_VORONOI_HD __host__ __device__
#else
#define ATV_VORONOI_HD
#endif

namespace ATV::observe::internal
{

/// Bins locate candidates. Bisectors use the original relative coordinate:
/// subtracting two separately wrapped positions can change which side of
/// the coincidence threshold a pair lies on.
class VoronoiSite
{
  public:
    static constexpr double kCoincident = 1e-6; ///< Minimum site separation [Å].

    // For n.p = h, allow 1e-12 Å along the normal and account for
    // rounding of the dot product and offset on distant faces.
    [[nodiscard]] ATV_VORONOI_HD static double plane_tolerance(double h, double normal)
    {
        return 1e-12 * normal + 8 * DBL_EPSILON * std::abs(h);
    }

    ATV_VORONOI_HD int index(int d, double x, double length, int bins)
    {
        const double r = std::fmod(x, length);
        position_[d] = x;
        const double wrapped = r < 0 ? r + length : r;
        const int i = static_cast<int>(wrapped / length * bins);
        bin_[d] = i < bins ? i : bins - 1;
        return bin_[d];
    }

    // Visit each bin once, even if the search spans several periods.
    ATV_VORONOI_HD void window(int d, double range, double length, int bins, int& start, int& width) const
    {
        const double reach = range / length * bins;
        const int full_span = (bins - 1) / 2;
        if (reach >= full_span)
        {
            start = 0;
            width = bins;
            return;
        }
        const int span = 1 + static_cast<int>(reach);
        start = bin_[d] - span;
        width = 2 * span + 1;
    }

    // Return false for a coincident pair. Apply the minimum-image convention
    // once, before adding any lattice translation. For each axis only the
    // nearest component and its opposite across the seam can have |a| < L.
    template <class Box, class Visit>
    [[nodiscard]] ATV_VORONOI_HD bool visit_images(const VoronoiSite& other, const Box& box, double range,
                                                   Visit visit) const
    {
        double dr[3];
        for (int d = 0; d < 3; ++d)
        {
            const double length = box.length(d);
            // Nearby coordinates retain their difference even far from the
            // origin. If the difference can lose a whole cutoff, reduce
            // both endpoints so a small partner still contributes.
            double delta = other.position_[d] - position_[d];
            if (std::abs(delta) * DBL_EPSILON >= kCoincident)
                delta = std::remainder(other.position_[d], length) - std::remainder(position_[d], length);
            // Rounding a quotient can leave the wrong nearest image.
            dr[d] = delta;
            if (std::abs(delta) > 0.5 * length)
            {
                dr[d] =
                    std::abs(delta) <= length ? delta - std::copysign(length, delta) : std::remainder(delta, length);
            }
        }
        const double r = distance(dr[0], dr[1], dr[2]);
        if (r < kCoincident)
            return false;
        if (r > range)
            return true;
        visit(dr[0], dr[1], dr[2], r);

        double opposite[3];
        int mask = 0;
        for (int d = 0; d < 3; ++d)
        {
            const double length = box.length(d);
            opposite[d] = dr[d] - std::copysign(length, dr[d]);
            if (std::abs(opposite[d]) < length && std::abs(opposite[d]) <= range)
                mask |= 1 << d;
        }
        // Each nonempty subset selects a distinct translated image.
        for (int bits = mask; bits; bits = (bits - 1) & mask)
        {
            const double x = bits & 1 ? opposite[0] : dr[0];
            const double y = bits & 2 ? opposite[1] : dr[1];
            const double z = bits & 4 ? opposite[2] : dr[2];
            const double radius = distance(x, y, z);
            if (radius <= range)
                visit(x, y, z, radius);
        }
        return true;
    }

  private:
    // Keep the same FP64 rounding at the coincidence threshold on both backends.
    [[nodiscard]] ATV_VORONOI_HD static double distance(double x, double y, double z)
    {
        return std::sqrt(std::fma(z, z, std::fma(x, x, y * y)));
    }

    double position_[3];
    int bin_[3];
};

} // namespace ATV::observe::internal

#undef ATV_VORONOI_HD
