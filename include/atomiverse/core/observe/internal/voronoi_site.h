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

/// A site in the centred periodic box and its spatial bin.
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
        // Reduce once per site, so every bisector uses the same coordinates.
        const double r = std::remainder(x, length);
        position_[d] = r;
        original_[d] = x;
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
            const double half = 0.5 * box.length(d);
            const double a = position_[d];
            const double b = other.position_[d];
            dr[d] = b - a;
            // Across the seam, subtract the boundary from each endpoint
            // first. Rounding b - a to a full period would erase the gap.
            if (std::abs(dr[d]) > half)
                dr[d] = (b - std::copysign(half, b)) - (a - std::copysign(half, a));
        }
        const double r = distance(dr[0], dr[1], dr[2]);
        double separation = r;
        const double tolerance = plane_tolerance(0, 1);
        if (std::abs(r - kCoincident) <= tolerance)
        {
            // Preserve the input-difference convention at the cutoff only
            // where subtraction resolves the plane tolerance.
            double relative[3];
            for (int d = 0; d < 3; ++d)
            {
                const double delta = other.original_[d] - original_[d];
                relative[d] = std::abs(delta) * DBL_EPSILON <= tolerance ? std::remainder(delta, box.length(d)) : dr[d];
            }
            separation = distance(relative[0], relative[1], relative[2]);
        }
        if (separation < kCoincident)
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
    double original_[3];
    int bin_[3];
};

} // namespace ATV::observe::internal

#undef ATV_VORONOI_HD
