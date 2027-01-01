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

// The half-space nrm.p <= offset. Positive rescaling leaves the cut unchanged.
struct VoronoiPlane
{
    double nrm[3];
    double offset;
};

// A thin oblique slab can lose its width in the rounded coordinates
// of distant vertices. Store n.p/n[k] as coordinate k instead. This
// shear preserves volumes and maps the close bisector to an axial cut.
class VoronoiShear
{
  public:
    static constexpr double kSpanRatio = 0x1p20;

    [[nodiscard]] ATV_VORONOI_HD int axis(int step = 0) const { return axes_[step]; }

    // Compensated determinant. In particular, identical components
    // cancel exactly, even if their products need rounding.
    [[nodiscard]] ATV_VORONOI_HD static double determinant(double a, double b, double c, double d)
    {
        const double product = b * c;
        return std::fma(a, d, -product) + std::fma(-b, c, product);
    }

    template <int N>
    [[nodiscard]] ATV_VORONOI_HD static int dominant_axis(const double* n)
    {
        int axis = 0;
        for (int d = 1; d < N; ++d)
        {
            if (std::abs(n[d]) > std::abs(n[axis]))
                axis = d;
        }
        return axis;
    }

    // Prefer opposing cuts to a closer one-sided cut. After fixing the
    // first direction, eliminate its pivot from the other normals and
    // choose the second pivot from the two remaining coordinates.
    template <class Box>
    ATV_VORONOI_HD void select(const VoronoiPlane* planes, int count, const Box& box)
    {
        for (int step = 0; step < 2; ++step)
        {
            double best = DBL_MAX;
            bool paired = false;
            for (int i = 0; i < count; ++i)
            {
                auto p = planes[i];
                if (step)
                    eliminate(p.nrm, 0);
                double span[3];
                for (int d = 0; d < 3; ++d)
                    span[d] = step && d == axis() ? 0 : std::abs(p.nrm[d]) * box.length(d);
                const int k = dominant_axis<3>(span);
                if (span[k] <= kSpanRatio * p.offset)
                    continue;
                const double transverse = span[(k + 1) % 3] + span[(k + 2) % 3];
                if (step && transverse <= kSpanRatio * p.offset)
                    continue;
                const double opposite = opposite_offset(planes, count, i);
                const bool opposed = opposite < span[k] / kSpanRatio;
                if (!opposed && (paired || step || transverse <= kSpanRatio * p.offset))
                    continue;
                // Compare widths as fractions of the projected box span.
                const double size = opposed ? (p.offset + opposite) / span[k] : p.offset;
                if (opposed == paired && size >= best)
                    continue;
                paired = opposed;
                best = size;
                axes_[step] = k;
                for (int d = 0; d < 3; ++d)
                    normals_[step][d] = p.nrm[d];
            }
            if (!paired)
                break;
        }
    }

    ATV_VORONOI_HD void transform_normal(double* n) const
    {
        eliminate(n, 0);
        if (axis(1) >= 0)
            eliminate(n, 1);
    }

    [[nodiscard]] ATV_VORONOI_HD double shift(const double* p, int step = 0) const
    {
        const int k = axis(step);
        const int i = (k + 1) % 3;
        const int j = (k + 2) % 3;
        const auto* n = normals_[step];
        return (n[i] * p[i] + n[j] * p[j]) / n[k];
    }

    // Undo the shears in reverse order for physical distance pruning.
    [[nodiscard]] ATV_VORONOI_HD double radius2(const double* p) const
    {
        double x[]{p[0], p[1], p[2]};
        if (axis(1) >= 0)
            x[axis(1)] -= shift(x, 1);
        if (axis() >= 0)
            x[axis()] -= shift(x);
        return x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    }

    [[nodiscard]] ATV_VORONOI_HD double extent(int d, const double* half) const
    {
        double bounds[]{half[0], half[1], half[2]};
        for (int step = 0; step < 2 && axis(step) >= 0; ++step)
        {
            const int k = axis(step);
            const auto* n = normals_[step];
            for (int i = 0; i < 3; ++i)
            {
                if (i != k)
                    bounds[k] += std::abs(n[i] / n[k]) * bounds[i];
            }
        }
        return bounds[d];
    }

  private:
    // Express the nearest opposing offset in the current normal's scale.
    [[nodiscard]] ATV_VORONOI_HD static double opposite_offset(const VoronoiPlane* planes, int count, int i)
    {
        const auto* a = planes[i].nrm;
        const int k = dominant_axis<3>(a);
        double offset = DBL_MAX;
        for (int j = 0; j < count; ++j)
        {
            const auto* b = planes[j].nrm;
            if (a[k] * b[k] >= 0)
                continue;
            // Allow rounding of proportional normals. This affects only
            // the choice of coordinates, never which planes are clipped.
            const double tol = 8 * DBL_EPSILON * std::abs(a[k] * b[k]);
            const int u = (k + 1) % 3;
            const int v = (k + 2) % 3;
            if (std::abs(determinant(a[u], a[k], b[u], b[k])) <= tol &&
                std::abs(determinant(a[v], a[k], b[v], b[k])) <= tol)
                offset = std::fmin(offset, -planes[j].offset * a[k] / b[k]);
        }
        return offset;
    }

    ATV_VORONOI_HD void eliminate(double* n, int step) const
    {
        const int k = axis(step);
        const auto* a = normals_[step];
        for (int d = 0; d < 3; ++d)
        {
            if (d != k)
                n[d] = determinant(n[d], n[k], a[d], a[k]) / a[k];
        }
    }

    int axes_[2]{-1, -1};
    double normals_[2][3]{};
};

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
        int axis = VoronoiShear::dominant_axis<N>(n);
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
