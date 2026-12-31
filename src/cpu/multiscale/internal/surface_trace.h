/// @file cpu/multiscale/internal/surface_trace.h
/// @brief Locate fixed sites on a mixed linear and bilinear surface.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::internal
{

using SurfaceRow = std::map<int, double>;

/// Agreement with the first hit alone is not transitive. Track the full
/// range only where a global nodal weight differs from that first hit.
class NodalWeightRanges
{
  public:
    static constexpr double kTolerance = 1e-12;

    /// @param tolerance Largest spread that the coordinates of the point can cause.
    bool include(int point, int node, double first, double weight, double tolerance = kTolerance)
    {
        if (!(std::abs(first - weight) <= tolerance))
            return false;
        if (first == weight)
            return true;
        auto& [low, high] = ranges_[point].try_emplace(node, first, first).first->second;
        low = std::min(low, weight);
        high = std::max(high, weight);
        return high - low <= tolerance;
    }

    void reset(int point) { ranges_.erase(point); }

  private:
    std::unordered_map<int, std::map<int, std::pair<double, double>>> ranges_;
};

/// The projected map is one-to-one if its affine Jacobian is positive at
/// every corner. Check this even for faces that have no sites nearby.
class SurfaceFace
{
  public:
    static constexpr double kTolerance = 1e-12;
    static constexpr double kRoundoff = 32 * std::numeric_limits<double>::epsilon();
    /// A point computed from the corners is off by a few units in the last place of its coordinates.
    static constexpr double kCoordinate = 8 * std::numeric_limits<double>::epsilon();

    SurfaceFace(std::span<const Vec3> position, std::span<const int> face) : face_(face), position_(position)
    {
        for (int d = 0; d < 3; ++d)
        {
            const auto [lo, hi] = std::ranges::minmax(face, {}, [&](int n) { return position[n][d]; });
            const double extent = position[hi][d] - position[lo][d];
            // A long in-plane edge gives no extra slack in a constant coordinate.
            // Far from the origin the coordinates themselves are coarser than that.
            coordinate_[d] = kCoordinate * std::max(std::abs(position[lo][d]), std::abs(position[hi][d]));
            tolerance_[d] = std::max({kTolerance, kRoundoff * extent, coordinate_[d]});
            bounds_[d] = {position[lo][d] - tolerance_[d], position[hi][d] + tolerance_[d]};
        }
        const Vec3& origin = position[face[0]];
        Vec3 first = position[face[1]] - origin;
        Vec3 second = position[face.back()] - origin;
        Vec3 twist;
        if (face.size() == 4)
        {
            twist = position[face[2]] - origin - first - second;
            center_ = (first + second) * 0.5 + twist * 0.25;
            first = first + twist * 0.5;
            second = second + twist * 0.5;
        }
        // Area / squared Frobenius norm = sigma1*sigma2 / (sigma1^2 + sigma2^2).
        // Rescale before taking products. Cross products avoid subtracting nearly
        // equal entries of the metric on a long, narrow face.
        const double magnitude =
            std::max(std::hypot(first.x(), first.y(), first.z()), std::hypot(second.x(), second.y(), second.z()));
        if (!(magnitude > 0) || !std::isfinite(magnitude))
            throw std::invalid_argument("add_surface_ties: degenerate face");
        scale_ = std::scalbn(1., std::ilogb(magnitude));
        first_ = first / scale_;
        second_ = second / scale_;
        normal_ = area(first_, second_);
        if (!(normal_.norm() > 1e-10 * (first_.norm_squared() + second_.norm_squared())))
            throw std::invalid_argument("add_surface_ties: degenerate face");
        const auto cross_term = twist / scale_;
        determinant_ = normal_.norm_squared();
        a_ = area(cross_term, second_).dot(normal_) / determinant_;
        b_ = area(first_, cross_term).dot(normal_) / determinant_;
        if (!(std::abs(a_) + std::abs(b_) < 2 - 1e-10))
        {
            // A regular warped face can fold in the central tangent plane.
            // Looking along the bilinear term removes s*t altogether. The
            // projected determinant is constant and must be well resolved.
            determinant_ = normal_.dot(cross_term);
            const double scale = (first_.norm_squared() + second_.norm_squared()) * cross_term.norm();
            if (!(std::abs(determinant_) > 1e-10 * scale))
                throw std::invalid_argument("add_surface_ties: folded or singular quadrilateral projection");
            normal_ = cross_term;
            a_ = b_ = 0;
        }
        // How far the coordinates can move a weight: |dx| and |dy| below, for a point off by coordinate_.
        const Vec3 along_x = second_.cross(normal_) / (determinant_ * scale_);
        const Vec3 along_y = normal_.cross(first_) / (determinant_ * scale_);
        double shift = 0;
        for (int d = 0; d < 3; ++d)
            shift += coordinate_[d] * (std::abs(along_x[d]) + std::abs(along_y[d]));
        // On a face as thin as the spacing of the coordinates no weight is meaningful.
        weight_tolerance_ = std::clamp(2 * shift, kTolerance, 1e-6);
    }

    [[nodiscard]] double weight_tolerance() const { return weight_tolerance_; }

    [[nodiscard]] auto bounds(int d) const { return bounds_[d]; }

    /// An empty row denotes a miss, including points off the physical surface.
    [[nodiscard]] SurfaceRow locate(const Vec3& point) const
    {
        for (int d = 0; d < 3; ++d)
        {
            if (point[d] < bounds_[d].first || point[d] > bounds_[d].second)
                return {};
        }
        // At a vertex use the nodal property directly, even when the two
        // roots of the inverse quadratic are almost indistinguishable.
        for (const int n : face_)
        {
            const Vec3& node = position_[n];
            if (point.x() == node.x() && point.y() == node.y() && point.z() == node.z())
                return {{n, 1}};
        }
        if (auto hit = edge_hit(point); !hit.empty())
            return hit;
        const Vec3& origin = position_[face_[0]];
        const Vec3 relative = point - origin;
        const Vec3 gap = (relative - center_) / scale_;
        const double x = area(gap, second_).dot(normal_) / determinant_;
        const double y = area(first_, gap).dot(normal_) / determinant_;
        std::array<double, 4> w{1 - x - y, x, y, 0};
        if (face_.size() == 3 &&
            normal_.norm() <= kRoundoff / kTolerance * (first_.norm_squared() + second_.norm_squared()))
        {
            // On a narrow triangle even one bit lost in a vertex difference
            // can move an exact edge point outside the barycentric tolerance.
            // Compute all three signed subareas at the point, so no single
            // vertex is privileged and no small weight is found by subtraction.
            std::array<Vec3, 3> high;
            std::array<Vec3, 3> low;
            for (int i = 0; i < 3; ++i)
            {
                const Vec3& node = position_[face_[i]];
                const Vec3 delta = node - point;
                // TwoDiff recovers the tail of node - point before scaling.
                const Vec3 pivot = node - delta;
                high[i] = delta / scale_;
                low[i] = ((node - (delta + pivot)) + (pivot - point)) / scale_;
            }
            for (int i = 0; i < 3; ++i)
            {
                const int j = (i + 1) % 3;
                const int k = (i + 2) % 3;
                const Vec3 tail = high[j].cross(low[k]) + low[j].cross(high[k]);
                w[i] = (area(high[j], high[k]) + tail).dot(normal_);
            }
            const double total = w[0] + w[1] + w[2];
            for (int i = 0; i < 3; ++i)
                w[i] /= total;
        }
        else if (face_.size() == 4)
        {
            // In centered coordinates s,t, x = s + a*s*t and y = t + b*s*t.
            // Solve h = (x - a*h)(y - b*h) for h = s*t. Rationalizing the
            // positive-Jacobian root also covers zero twist without division by a*b.
            const double c = 1 + a_ * y + b_ * x;
            const double discriminant = c * c - 4 * a_ * b_ * x * y;
            if (!(c > 0 && discriminant >= 0))
                return {};
            const double h = 2 * x * y / (c + std::sqrt(discriminant));
            const double u = 0.5 + x - a_ * h;
            const double v = 0.5 + y - b_ * h;
            w = {(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v};
        }

        for (double value : w)
        {
            if (!(value >= -weight_tolerance_) || !std::isfinite(value))
                return {};
        }

        // Suppress roundoff on exact edges only when the reduced support
        // still reproduces the point. Several small positive weights can
        // together carry a resolvable displacement on a long face.
        for (const double cutoff : {kRoundoff, 0.})
        {
            double sum = 0;
            for (double value : w)
            {
                if (value > cutoff)
                    sum += value;
            }
            Vec3 residual = relative;
            SurfaceRow row;
            for (std::size_t i = 0; i < face_.size(); ++i)
            {
                if (w[i] <= cutoff)
                    continue;
                const double weight = w[i] / sum;
                row.emplace(face_[i], weight);
                residual = residual - (position_[face_[i]] - origin) * weight;
            }
            if (std::abs(residual.x()) <= tolerance_.x() && std::abs(residual.y()) <= tolerance_.y() &&
                std::abs(residual.z()) <= tolerance_.z())
                return row;
        }
        return {};
    }

  private:
    [[nodiscard]] SurfaceRow edge_hit(const Vec3& point) const
    {
        // At an edge of a skew face the inverse quadratic can have nearly
        // coincident roots. Resolve an exactly collinear site in one dimension.
        if (face_.size() == 4)
        {
            for (std::size_t i = 0; i < face_.size(); ++i)
            {
                const int n = face_[i];
                const int m = face_[(i + 1) % face_.size()];
                const auto edge = (position_[m] - position_[n]) / scale_;
                const auto offset = (point - position_[n]) / scale_;
                const auto cross = area(edge, offset);
                if (cross.x() != 0 || cross.y() != 0 || cross.z() != 0)
                    continue;
                int axis = 0;
                for (int d = 1; d < 3; ++d)
                {
                    if (std::abs(edge[d]) > std::abs(edge[axis]))
                        axis = d;
                }
                const double fraction = offset[axis] / edge[axis];
                if (fraction > 0 && fraction < 1)
                    return {{n, 1 - fraction}, {m, fraction}};
            }
        }
        return {};
    }

    // Compensate the rounded second product in each two-by-two determinant.
    // Thin faces can otherwise lose even points that lie exactly on an edge.
    static Vec3 area(const Vec3& a, const Vec3& b)
    {
        Vec3 result;
        for (int i = 0; i < 3; ++i)
        {
            const int j = (i + 1) % 3;
            const int k = (i + 2) % 3;
            const double p = a[k] * b[j];
            result[i] = std::fma(a[j], b[k], -p) + std::fma(-a[k], b[j], p);
        }
        return result;
    }

    std::span<const int> face_;
    std::span<const Vec3> position_;
    Vec3 center_, first_, second_, normal_, tolerance_, coordinate_;
    std::array<std::pair<double, double>, 3> bounds_{};
    double a_, b_, scale_, determinant_, weight_tolerance_;
};

inline std::vector<SurfaceRow> surface_trace(std::span<const Vec3> nodes, std::span<const std::vector<int>> faces,
                                             std::span<const Vec3> points)
{
    // Choose a unique cycle and traversal order so that a shared edge always
    // yields the same row, including the last bit of a rounded weight.
    std::vector<std::vector<int>> order(faces.begin(), faces.end());
    for (auto& face : order)
    {
        if (face.size() != 3 && face.size() != 4)
            throw std::invalid_argument("add_surface_ties: give three or four nodes per face");
        for (const int n : face)
        {
            if (n < 0 || static_cast<std::size_t>(n) >= nodes.size() || std::ranges::count(face, n) != 1)
                throw std::invalid_argument("add_surface_ties: use distinct node rows in range");
        }
        std::ranges::rotate(face, std::ranges::min_element(face));
        if (face[1] > face.back())
            std::reverse(face.begin() + 1, face.end());
    }
    std::ranges::sort(order);

    // Index sites once. Each convex combination lies in the face's bounding
    // box, so use the sparsest of its three coordinate intervals.
    std::array<std::vector<int>, 3> sorted;
    for (int d = 0; d < 3; ++d)
    {
        sorted[d].resize(points.size());
        std::iota(sorted[d].begin(), sorted[d].end(), 0);
        std::ranges::sort(sorted[d], {}, [&](int i) { return points[i][d]; });
    }
    std::vector<SurfaceRow> rows(points.size());
    std::vector<double> tolerance(points.size(), 0.);
    NodalWeightRanges ranges;
    for (const auto& face : order)
    {
        const SurfaceFace patch(nodes, face);
        std::span<const int> candidates = sorted[0];
        for (int d = 0; d < 3; ++d)
        {
            const auto [lo, hi] = patch.bounds(d);
            const auto coordinate = [&](int i) { return points[i][d]; };
            const auto begin = std::ranges::lower_bound(sorted[d], lo, {}, coordinate);
            const auto end = std::ranges::upper_bound(sorted[d], hi, {}, coordinate);
            if (static_cast<std::size_t>(end - begin) < candidates.size())
                candidates = {begin, end};
        }
        for (const int i : candidates)
        {
            auto hit = patch.locate(points[i]);
            if (hit.empty())
                continue;
            tolerance[i] = std::max(tolerance[i], patch.weight_tolerance());
            if (rows[i].empty())
            {
                rows[i] = std::move(hit);
                continue;
            }
            if (rows[i] == hit)
                continue;
            const auto compare = [&](int node, double first, double weight) {
                if (!ranges.include(i, node, first, weight, tolerance[i]))
                {
                    throw std::invalid_argument("add_surface_ties: conflicting nodal weights at point " +
                                                std::to_string(i));
                }
            };
            // A missing node carries zero load. Consume the common nodes once.
            for (const auto& [node, weight] : rows[i])
            {
                auto entry = hit.extract(node);
                compare(node, weight, entry.empty() ? 0. : entry.mapped());
            }
            for (const auto& [node, weight] : hit)
                compare(node, 0., weight);
        }
    }
    for (std::size_t i = 0; i < rows.size(); ++i)
    {
        if (rows[i].empty())
            throw std::invalid_argument("add_surface_ties: point " + std::to_string(i) + " lies outside the surface");
    }
    return rows;
}

} // namespace ATV::cpu::internal
