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

// Keep an unevaluated sum through cancellation in image translations,
// projected offsets and long, narrow polygons. TwoSum works in either
// operand order. An explicit FMA rounds the product before its residual.
class VoronoiWide
{
  public:
    ATV_VORONOI_HD VoronoiWide() = default;
    ATV_VORONOI_HD explicit VoronoiWide(double value) : hi_(value), lo_(0) {}
    ATV_VORONOI_HD explicit operator double() const { return hi_; }

    ATV_VORONOI_HD VoronoiWide operator+(VoronoiWide b) const
    {
        const auto s = sum(hi_, b.hi_);
        const auto t = sum(lo_, b.lo_);
        const auto r = sum(s.hi_, s.lo_ + t.hi_);
        return sum(r.hi_, r.lo_ + t.lo_);
    }

    ATV_VORONOI_HD VoronoiWide operator-(VoronoiWide b) const { return *this + VoronoiWide(-b.hi_, -b.lo_); }

    ATV_VORONOI_HD VoronoiWide operator*(VoronoiWide b) const
    {
        const double product = std::fma(hi_, b.hi_, 0.0);
        const double error = std::fma(hi_, b.hi_, -product);
        return sum(product, error + (hi_ * b.lo_ + lo_ * b.hi_));
    }

    ATV_VORONOI_HD VoronoiWide operator/(VoronoiWide b) const
    {
        const double q = hi_ / b.hi_;
        const auto remainder = *this - b * VoronoiWide(q);
        return sum(q, remainder.hi_ / b.hi_);
    }

  private:
    ATV_VORONOI_HD VoronoiWide(double hi, double lo) : hi_(hi), lo_(lo) {}

    ATV_VORONOI_HD static VoronoiWide sum(double a, double b)
    {
        const double s = a + b;
        const double z = s - a;
        return {s, (a - (s - z)) + (b - z)};
    }

    double hi_, lo_;
};

// The half-space nrm.p <= offset. Positive rescaling leaves the cut unchanged.
template <class T>
struct VoronoiPlane
{
    T nrm[3];
    T offset;
};

/// A site, its periodic representative and its spatial bin.
class VoronoiSite
{
  public:
    static constexpr double kCoincident = 1e-6; ///< Minimum site separation [Å].

    // Beyond 18 bits of cancellation the rounding of box-scale vertices
    // can approach the volume error budget. Test self images as well.
    [[nodiscard]] ATV_VORONOI_HD static bool needs_refinement(double residual, double scale)
    {
        return residual * 0x1p18 < scale;
    }

    template <int N, class T>
    [[nodiscard]] ATV_VORONOI_HD static int dominant_axis(const T* n)
    {
        int axis = 0;
        for (int d = 1; d < N; ++d)
        {
            if (std::abs(static_cast<double>(n[d])) > std::abs(static_cast<double>(n[axis])))
                axis = d;
        }
        return axis;
    }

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
        int axis = dominant_axis<N>(n);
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

    [[nodiscard]] ATV_VORONOI_HD static int wrap_bin(int i, int bins)
    {
        return i < 0 ? i + bins : i >= bins ? i - bins : i;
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
    template <class T, class Box, class Visit>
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
        // Preserve the FP64 relative-coordinate decision at the cutoff.
        if (std::abs(dr[0]) < kCoincident && std::abs(dr[1]) < kCoincident && std::abs(dr[2]) < kCoincident &&
            distance(dr[0], dr[1], dr[2]) < kCoincident)
            return false;

        // Compute the same displacement in both directions and on every
        // pass. A third site may change the precision of a cell, never
        // the relative coordinates of a pair.
        T nearest[3];
        for (int d = 0; d < 3; ++d)
        {
            const double length = box.length(d);
            const double delta = std::abs(other.original_[d] - original_[d]);
            if (delta <= 0.5 * length)
            {
                nearest[d] = T(other.original_[d]) - T(original_[d]);
                continue;
            }
            const double a = position_[d];
            const double b = other.position_[d];
            // Recentring a multi-period input rounds the difference
            // before reduction. Preserve that convention for a component
            // indistinguishable from the cutoff at the input precision.
            // Near a lattice point the shift can erase the endpoint
            // itself. Apply the same 18-bit loss bound to both offsets.
            const double uncertainty = delta * DBL_EPSILON;
            if (delta > 1.5 * length && uncertainty <= plane_tolerance(0, 1) &&
                std::abs(std::abs(dr[d]) - kCoincident) <= uncertainty && !needs_refinement(std::abs(a), delta) &&
                !needs_refinement(std::abs(b), delta))
            {
                nearest[d] = T(dr[d]);
                continue;
            }
            nearest[d] = T(b) - T(a);
            const double shift = static_cast<double>(nearest[d]) - dr[d];
            if (std::abs(shift) > 0.5 * length)
            {
                // Measure each endpoint from its own side of the seam.
                const double half = std::copysign(0.5 * length, shift);
                nearest[d] = (T(b) - T(half)) - (T(a) + T(half));
            }
        }
        const double r =
            distance(static_cast<double>(nearest[0]), static_cast<double>(nearest[1]), static_cast<double>(nearest[2]));
        if (r > range)
            return true;
        visit(nearest[0], nearest[1], nearest[2], r);

        T opposite[3];
        int mask = 0;
        for (int d = 0; d < 3; ++d)
        {
            const double length = box.length(d);
            const auto component = static_cast<double>(nearest[d]);
            opposite[d] = nearest[d] - T(std::copysign(length, component));
            if (component != 0 && std::abs(static_cast<double>(opposite[d])) <= range)
                mask |= 1 << d;
        }
        // Each nonempty subset selects a distinct translated image.
        for (int bits = mask; bits; bits = (bits - 1) & mask)
        {
            const T x = bits & 1 ? opposite[0] : nearest[0];
            const T y = bits & 2 ? opposite[1] : nearest[1];
            const T z = bits & 4 ? opposite[2] : nearest[2];
            const double radius = distance(static_cast<double>(x), static_cast<double>(y), static_cast<double>(z));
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
