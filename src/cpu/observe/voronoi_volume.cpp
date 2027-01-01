/// @file cpu/observe/voronoi_volume.cpp
/// @brief Periodic Voronoi cell volumes via convex bisector clipping.

#include "atomiverse/cpu/observe/voronoi_volume.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/observe/internal/voronoi_site.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/internal/voronoi_snapshot.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu
{

namespace
{
using observe::internal::VoronoiShear;
using observe::internal::VoronoiSite;

using Vec3 = std::array<double, 3>;
/// Convex cell as independent face loops (no shared vertex indexing — faces
/// are clipped independently and the cap face is rebuilt per cut).
using Polygon = std::vector<Vec3>;
using Cell = std::vector<Polygon>;

double dot3(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

Vec3 cross3(const Vec3& a, const Vec3& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

/// Axis-aligned cuboid [-h0,h0]x[-h1,h1]x[-h2,h2] centred at the origin.
Cell box_cuboid(double h0, double h1, double h2)
{
    const Vec3 v000{-h0, -h1, -h2};
    const Vec3 v100{h0, -h1, -h2};
    const Vec3 v010{-h0, h1, -h2};
    const Vec3 v110{h0, h1, -h2};
    const Vec3 v001{-h0, -h1, h2};
    const Vec3 v101{h0, -h1, h2};
    const Vec3 v011{-h0, h1, h2};
    const Vec3 v111{h0, h1, h2};
    return {
        {v000, v010, v110, v100}, // z = -h2
        {v001, v101, v111, v011}, // z = +h2
        {v000, v100, v101, v001}, // y = -h1
        {v010, v011, v111, v110}, // y = +h1
        {v000, v001, v011, v010}, // x = -h0
        {v100, v110, v111, v101}, // x = +h0
    };
}

double max_vertex_norm(const Cell& cell, const VoronoiShear& shear)
{
    double r2 = 0.0;
    for (const Polygon& poly : cell)
    {
        for (const Vec3& p : poly)
            r2 = std::max(r2, shear.radius2(p.data()));
    }
    return std::sqrt(r2);
}

/// Clip `cell` by the half-space \(p\cdot n \le h\) (h > 0, origin inside).
/// @return True when the plane actually cut the cell.
bool clip_cell(Cell& cell, const Vec3& nrm, double h)
{
    const double eps = VoronoiSite::plane_tolerance(h, 1);
    const auto outside = [&](const Vec3& p) { return dot3(p, nrm) - h > eps; };
    if (std::ranges::none_of(cell, [&](const Polygon& face) { return std::ranges::any_of(face, outside); }))
        return false;

    Cell out;
    out.reserve(cell.size() + 1);
    using Edge = std::pair<Vec3, Vec3>;
    std::vector<Edge> edges;
    for (const Polygon& poly : cell)
    {
        Polygon np;
        bool ends_with_exit = false;
        const std::size_t m = poly.size();
        for (std::size_t k = 0; k < m; ++k)
        {
            const Vec3& a = poly[k];
            const Vec3& b = poly[(k + 1) % m];
            const double da = dot3(a, nrm) - h;
            const double db = dot3(b, nrm) - h;
            // The tolerance decides whether to cut at all. Once cutting,
            // keep only the shared boundary on both faces. A tolerance
            // band can cover a finite area on a nearly parallel face.
            if (da <= 0)
                np.push_back(a);
            if ((da <= 0) == (db <= 0))
                continue;

            // Reuse a retained endpoint exactly, including on the cap.
            Vec3 p = da == 0 ? a : b;
            const bool interior = da != 0 && db != 0;
            if (interior)
                VoronoiSite::intersect<3>(a.data(), b.data(), da, db, nrm.data(), h, p.data());
            // The clipped face connects each exit to the next entry.
            // Near a corner, rounding can give more than two crossings.
            // Reverse each such edge for the cap, including the one
            // across the loop boundary if the face started outside.
            if (da > 0 && !np.empty() && p != np.back())
                edges.emplace_back(p, np.back());
            ends_with_exit = da <= 0;
            if (interior)
                np.push_back(p);
        }
        if (ends_with_exit && np.front() != np.back())
            edges.emplace_back(np.front(), np.back());
        if (np.size() >= 3)
            out.push_back(std::move(np));
    }

    // Join the exact endpoints shared by adjacent faces. Sorting by
    // polar angle can swap distinct vertices on a very thin cap.
    while (!edges.empty())
    {
        Polygon cap;
        cap.reserve(edges.size());
        auto next = edges.end() - 1;
        do
        {
            cap.push_back(next->first);
            const Vec3 end = next->second;
            *next = edges.back();
            edges.pop_back();
            if (end == cap.front())
                break;
            next = std::ranges::find(edges, end, &Edge::first);
            if (next == edges.end())
                throw std::runtime_error("VoronoiVolume: open cut boundary");
        } while (true);
        if (cap.size() >= 3)
            out.push_back(std::move(cap));
    }
    cell = std::move(out);
    return true;
}

/// Cell volume by per-face pyramid decomposition about the origin (which is
/// strictly interior: every bisector plane sits at distance > 0).
double cell_volume(const Cell& cell)
{
    double vol = 0.0;
    for (const Polygon& poly : cell)
    {
        double s = 0.0;
        for (std::size_t k = 1; k + 1 < poly.size(); ++k)
            s += dot3(poly[0], cross3(poly[k], poly[k + 1]));
        vol += std::abs(s) / 6.0;
    }
    return vol;
}

struct Plane
{
    double dist; ///< [Å] distance from the site to the bisector.
    Vec3 nrm;    ///< Unit normal (towards the neighbor image).
};

/// One linked list per periodic bin.
struct Bins
{
    const Box& box;
    double initial_range;
    int shape[3]{};
    std::vector<VoronoiSite> sites;
    std::vector<int> first, next;

    explicit Bins(const Frame& frame) : box(frame.box)
    {
        const int n = frame.nlocal();
        initial_range = std::max(VoronoiSite::kCoincident, 2 * std::cbrt(box.volume() / n));
        const int count = internal::voronoi_bins(frame, initial_range, shape);
        first.assign(count, -1);
        next.resize(n);
        sites.resize(n);
        const auto x = frame.span(kAtom_x);
        const auto y = frame.span(kAtom_y);
        const auto z = frame.span(kAtom_z);
        for (int i = 0; i < n; ++i)
        {
            const Vec3 position{x[i], y[i], z[i]};
            int key = 0;
            for (int d = 0; d < 3; ++d)
                key = key * shape[d] + sites[i].index(d, position[d], box.length(d), shape[d]);
            next[i] = std::exchange(first[key], i);
        }
    }

    /// Collect the next spherical shell in the infinite lattice of bins.
    void collect(int i, double inner, double outer, std::vector<Plane>& planes) const
    {
        const auto& origin = sites[i];
        std::array<int, 3> start{};
        std::array<int, 3> width{};
        for (int d = 0; d < 3; ++d)
            origin.window(d, outer, box.length(d), shape[d], start[d], width[d]);
        planes.clear();
        for (int a = start[0]; a < start[0] + width[0]; ++a)
        {
            for (int b = start[1]; b < start[1] + width[1]; ++b)
            {
                for (int c = start[2]; c < start[2] + width[2]; ++c)
                {
                    const int index[3] = {a, b, c};
                    int key = 0;
                    for (int d = 0; d < 3; ++d)
                        key = key * shape[d] + VoronoiSite::wrap_bin(index[d], shape[d]);
                    for (int j = first[key]; j >= 0; j = next[j])
                    {
                        if (j == i)
                            continue;
                        const auto add = [&](double x, double y, double z, double r) {
                            if (r > inner)
                                planes.push_back({0.5 * r, {x / r, y / r, z / r}});
                        };
                        if (!origin.visit_images(sites[j], box, outer, add))
                        {
                            throw std::runtime_error("VoronoiVolume: coincident sites (rows " + std::to_string(i) +
                                                     ", " + std::to_string(j) + ")");
                        }
                    }
                }
            }
        }
        std::ranges::sort(planes, {}, &Plane::dist);
    }
};

} // namespace

int internal::voronoi_bins(const Frame& frame, double spacing, int (&shape)[3])
{
    int count = 1;
    for (int d = 0; d < 3; ++d)
    {
        const int available = frame.nlocal() / count;
        shape[d] = static_cast<int>(std::clamp(frame.box.length(d) / spacing, 1.0, static_cast<double>(available)));
        count *= shape[d];
    }
    return count;
}

void internal::validate_voronoi_snapshot(const Frame& frame)
{
    const int n = frame.nlocal();
    if (n <= 0)
        throw std::invalid_argument("VoronoiVolume: empty frame");
    const Box& box = frame.box;
    if (!box.is_orthorhombic())
        throw std::invalid_argument("VoronoiVolume: orthorhombic boxes only (triclinic unsupported)");
    const double L[3] = {box.length(0), box.length(1), box.length(2)};
    for (double d : L)
    {
        if (!(d > 0.0) || !std::isfinite(d))
            throw std::invalid_argument("VoronoiVolume: box edges must be > 0 [Å]");
    }

    if (box.periodic() != std::array{true, true, true})
        throw std::invalid_argument("VoronoiVolume: use a fully periodic box");

    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto z = frame.span(kAtom_z);
    for (int i = 0; i < n; ++i)
    {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i]) || !std::isfinite(z[i]))
            throw std::invalid_argument("VoronoiVolume: coordinates must be finite at row " + std::to_string(i));
    }
}

std::vector<double> VoronoiVolume::volumes(const Frame& frame) const
{
    internal::validate_voronoi_snapshot(frame);
    const int n = frame.nlocal();
    const Bins bins(frame);
    const auto& box = frame.box;
    std::vector<double> out(n);
    std::vector<Plane> planes;
    for (int i = 0; i < n; ++i)
    {
        Cell cell = box_cuboid(0.5 * box.length(0), 0.5 * box.length(1), 0.5 * box.length(2));
        VoronoiShear shear;
        double rmax = max_vertex_norm(cell, shear);
        // A bisector beyond the farthest remaining vertex cannot cut
        // the cell. Expand the search only for sites next to a void.
        double inner = 0;
        double outer = bins.initial_range;
        do
        {
            bins.collect(i, inner, outer, planes);
            if (inner == 0)
            {
                // An axial neighbor can be closer than the thin strip.
                // No projected box span exceeds the box diagonal.
                for (const Plane& p : planes)
                {
                    if (p.dist * VoronoiShear::kSpanRatio >= 2 * rmax)
                        break;
                    shear.align(p.nrm.data(), p.dist, box);
                    if (shear.axis() >= 0)
                        break;
                }
                if (shear.axis() >= 0)
                {
                    for (auto& face : cell)
                    {
                        for (auto& point : face)
                            point[shear.axis()] += shear.shift(point.data());
                    }
                }
            }
            for (Plane& p : planes)
            {
                if (p.dist >= rmax)
                    break;
                if (shear.axis() >= 0)
                    shear.transform_normal(p.nrm.data());
                if (clip_cell(cell, p.nrm, p.dist))
                    rmax = max_vertex_norm(cell, shear);
            }
            inner = outer;
            outer *= 2;
        } while (inner < 2 * rmax);
        const double volume = cell_volume(cell);
        if (!(volume > 0 && std::isfinite(volume)))
            throw std::runtime_error("VoronoiVolume: invalid volume at row " + std::to_string(i));
        out[static_cast<std::size_t>(i)] = volume;
    }
    return out;
}

} // namespace ATV::cpu
