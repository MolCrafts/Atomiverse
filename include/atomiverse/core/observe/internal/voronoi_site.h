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

/// A site, its periodic representative and its spatial bin.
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

    // Adjacent faces traverse a crossing in opposite directions. Start
    // at the closer endpoint (inside on a tie) for identical rounding.
    // Interpolation across a long edge can cancel a thin cell's width.
    // Solve n.p = h along the largest normal component when possible.
    template <int N>
    ATV_VORONOI_HD static void intersect(const double* a, const double* b, double da, double db, const double* n,
                                         double h, double* p)
    {
        const bool from_a = std::abs(da) < std::abs(db) || (da == -db && da < 0);
        const double* start = from_a ? a : b;
        const double* end = from_a ? b : a;
        const double t = from_a ? da / (da - db) : db / (db - da);
        int axis = 0;
        for (int d = 1; d < N; ++d)
        {
            if (std::abs(n[d]) > std::abs(n[axis]))
                axis = d;
        }
        if (start[axis] == end[axis])
        {
            // A fixed coordinate cannot recover a lost strip width.
            // Solve along the edge only if its projected span dominates
            // the offset. Otherwise division amplifies cancellation
            // between the offset and the fixed term on nearly parallel cuts.
            double scale = std::abs(h) + std::abs(n[axis] * start[axis]);
            for (int d = 0; d < N; ++d)
            {
                const double span = std::abs(n[d] * (end[d] - start[d]));
                if (span > scale)
                {
                    scale = span;
                    axis = d;
                }
            }
        }
        for (int d = 0; d < N; ++d)
        {
            if (d == axis)
                continue;
            p[d] = std::fma(t, end[d] - start[d], start[d]);
            h = std::fma(-n[d], p[d], h);
        }
        p[axis] = start[axis] == end[axis] ? start[axis] : h / n[axis];
    }

    ATV_VORONOI_HD int index(int d, double x, double length, int bins)
    {
        // Keep the centred representative for large translations.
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
            dr[d] = other.original_[d] - original_[d];
            // If subtraction can lose more than the plane tolerance,
            // subtract centred endpoints instead. At the seam measure
            // both offsets from the boundary to retain the signed gap.
            if (std::abs(dr[d]) * DBL_EPSILON > plane_tolerance(0, 1))
            {
                const double half = 0.5 * box.length(d);
                const double a = position_[d];
                const double b = other.position_[d];
                dr[d] = b - a;
                if (std::abs(dr[d]) > half)
                    dr[d] = (b - std::copysign(half, b)) - (a - std::copysign(half, a));
            }
        }
        box.min_image(dr[0], dr[1], dr[2]);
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
    double original_[3];
    int bin_[3];
};

} // namespace ATV::observe::internal

#undef ATV_VORONOI_HD
