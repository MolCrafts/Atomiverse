#include "atomiverse/cpu/finite_element/element.h"

#include "atomiverse/cpu/finite_element/internal/enhanced_strain.h"
#include "atomiverse/cpu/finite_element/internal/point_location.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ATV::cpu::fem
{

namespace
{

constexpr double kThird = 1.0 / 3;

/// Slack of a reference coordinate, for points on a shared face.
constexpr double kEdgeSlack = 1e-9;

/// at^power for the small powers of a monomial.
double power(double at, int exponent)
{
    double out = 1;
    for (; exponent > 0; --exponent)
        out *= at;
    return out;
}

double monomial(const std::array<int, 3>& exponent, const Vec3& at)
{
    return power(at.x(), exponent[0]) * power(at.y(), exponent[1]) * power(at.z(), exponent[2]);
}

/// Invert a row-major square matrix by Gauss-Jordan elimination.
std::vector<double> inverse(std::vector<double> matrix, std::size_t size)
{
    constexpr double kSingular = 1e-10;
    std::vector<double> out(size * size, 0.0);
    for (std::size_t i = 0; i < size; ++i)
        out[i * size + i] = 1;
    for (std::size_t c = 0; c < size; ++c)
    {
        std::size_t pivot = c;
        for (std::size_t r = c; r < size; ++r)
        {
            if (std::abs(matrix[r * size + c]) > std::abs(matrix[pivot * size + c]))
                pivot = r;
        }
        const double scale = matrix[pivot * size + c];
        if (std::abs(scale) < kSingular)
        {
            throw std::invalid_argument("Element: the monomials do not determine one shape function "
                                        "per node");
        }
        for (auto* m : {&matrix, &out})
        {
            for (std::size_t k = 0; k < size; ++k)
            {
                std::swap((*m)[pivot * size + k], (*m)[c * size + k]);
                (*m)[c * size + k] /= scale;
            }
        }
        for (std::size_t r = 0; r < size; ++r)
        {
            const double factor = matrix[r * size + c];
            if (r == c || factor == 0)
                continue;
            for (auto* m : {&matrix, &out})
            {
                for (std::size_t k = 0; k < size; ++k)
                    (*m)[r * size + k] -= factor * (*m)[c * size + k];
            }
        }
    }
    return out;
}

/// A function, since a static element may be built before the statics here.
std::vector<Side> tetrahedron_sides() { return {{{1, 0, 0}, 0}, {{0, 1, 0}, 0}, {{0, 0, 1}, 0}, {{-1, -1, -1}, 1}}; }

std::vector<Side> hexahedron_sides()
{
    return {{{1, 0, 0}, 0}, {{0, 1, 0}, 0}, {{0, 0, 1}, 0}, {{-1, 0, 0}, 1}, {{0, -1, 0}, 1}, {{0, 0, -1}, 1}};
}

/// The map from the reference element to space, linearized at one point.
struct Jacobian
{
    std::array<Vec3, 3> dual; ///< gradient of each reference coordinate
    double measure = 0;       ///< volume, area or length per reference unit; 0 = unusable
};

Jacobian jacobian(int dimension, std::span<const Vec3> position, std::span<const Vec3> local)
{
    std::array<Vec3, 3> tangent; // tangent[r] = dx / d(reference r)
    for (std::size_t a = 0; a < position.size(); ++a)
    {
        for (int r = 0; r < dimension; ++r)
            tangent[r] = tangent[r] + position[a] * local[a][r];
    }
    Jacobian out;
    if (dimension == 1)
    {
        const double squared = tangent[0].norm_squared();
        if (squared > 0)
        {
            out.measure = std::sqrt(squared);
            out.dual[0] = tangent[0] / squared;
        }
        return out;
    }
    if (dimension == 2)
    {
        const Vec3 normal = tangent[0].cross(tangent[1]);
        const double area = normal.norm();
        if (area > 0 && std::isfinite(area))
        {
            const Vec3 unit = normal / area;
            out.measure = area;
            out.dual[0] = tangent[1].cross(unit) / area;
            out.dual[1] = unit.cross(tangent[0]) / area;
        }
        return out;
    }
    const std::array<Vec3, 3> cross{tangent[1].cross(tangent[2]), tangent[2].cross(tangent[0]),
                                    tangent[0].cross(tangent[1])};
    const double det = tangent[0].dot(cross[0]);
    if (det > 0)
    {
        out.measure = det;
        for (int r = 0; r < 3; ++r)
            out.dual[r] = cross[r] / det;
    }
    return out;
}

} // namespace

Element::Element(ElementTable table) : table_(std::move(table))
{
    const std::size_t size = table_.nodes.size();
    if (table_.dimension < 1 || table_.dimension > 3)
        throw std::invalid_argument("Element: the dimension must be 1, 2 or 3");
    if (size <= static_cast<std::size_t>(table_.dimension))
        throw std::invalid_argument("Element: give more nodes than reference dimensions");
    if (table_.monomials.size() != size)
        throw std::invalid_argument("Element: give as many monomials as nodes");
    if (table_.points.empty() || table_.sides.empty())
        throw std::invalid_argument("Element: give the quadrature points and the sides");
    std::vector<double> at_node(size * size);
    for (std::size_t n = 0; n < size; ++n)
    {
        for (std::size_t m = 0; m < size; ++m)
            at_node[n * size + m] = monomial(table_.monomials[m], table_.nodes[n]);
    }
    coefficient_ = inverse(std::move(at_node), size);
}

bool Element::contains(const Vec3& at) const
{
    return std::ranges::all_of(table_.sides,
                               [&](const Side& side) { return side.normal.dot(at) + side.offset >= -kEdgeSlack; });
}

void Element::values(const Vec3& at, std::span<double> out) const
{
    const std::size_t size = table_.nodes.size();
    std::ranges::fill(out, 0.0);
    for (std::size_t m = 0; m < size; ++m)
    {
        const double value = monomial(table_.monomials[m], at);
        for (std::size_t a = 0; a < size; ++a)
            out[a] += coefficient_[m * size + a] * value;
    }
}

void Element::gradients(const Vec3& at, std::span<Vec3> out) const
{
    const std::size_t size = table_.nodes.size();
    std::ranges::fill(out, Vec3{});
    for (std::size_t m = 0; m < size; ++m)
    {
        const auto& exponent = table_.monomials[m];
        for (int d = 0; d < 3; ++d)
        {
            if (exponent[d] == 0)
                continue;
            auto lower = exponent;
            --lower[d];
            const double slope = exponent[d] * monomial(lower, at);
            for (std::size_t a = 0; a < size; ++a)
                out[a][d] += coefficient_[m * size + a] * slope;
        }
    }
}

LinearSegment::LinearSegment()
    : Element({.dimension = 1,
               .order = 1,
               .nodes = {{0, 0, 0}, {1, 0, 0}},
               .monomials = {{0, 0, 0}, {1, 0, 0}},
               .points = {{{0.5, 0, 0}, 1.0}},
               .faces = {{{0, 1}}, {{1, 1}}},
               .sides = {{{1, 0, 0}, 0}, {{-1, 0, 0}, 1}}})
{
}

LinearTriangle::LinearTriangle()
    : Element({.dimension = 2,
               .order = 1,
               .nodes = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}},
               .monomials = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}},
               .points = {{{kThird, kThird, 0}, 0.5}},
               .faces = {{{0, 0.5}, {1, 0.5}}, {{1, 0.5}, {2, 0.5}}, {{2, 0.5}, {0, 0.5}}},
               .sides = {{{1, 0, 0}, 0}, {{0, 1, 0}, 0}, {{-1, -1, 0}, 1}}})
{
}

LinearTetrahedron::LinearTetrahedron()
    : Element({.dimension = 3,
               .order = 1,
               .nodes = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
               .monomials = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
               .points = {{{0.25, 0.25, 0.25}, 1.0 / 6}},
               .faces = {{{1, kThird}, {2, kThird}, {3, kThird}},
                         {{0, kThird}, {2, kThird}, {3, kThird}},
                         {{0, kThird}, {1, kThird}, {3, kThird}},
                         {{0, kThird}, {1, kThird}, {2, kThird}}},
               .sides = tetrahedron_sides()})
{
}

namespace
{

// Four-point rule of degree 2 on the tetrahedron: a = (5 - sqrt 5) / 20.
constexpr double kNear = 0.1381966011250105, kFar = 1 - 3 * kNear;

// Two-point Gauss rule on [0, 1]: (1 -+ 1 / sqrt 3) / 2.
constexpr double kLow = 0.21132486540518713, kHigh = 1 - kLow;

} // namespace

QuadraticTetrahedron::QuadraticTetrahedron()
    : Element({.dimension = 3,
               .order = 2,
               .nodes = {{0, 0, 0},
                         {1, 0, 0},
                         {0, 1, 0},
                         {0, 0, 1},
                         {0.5, 0, 0},
                         {0.5, 0.5, 0},
                         {0, 0.5, 0},
                         {0, 0, 0.5},
                         {0.5, 0, 0.5},
                         {0, 0.5, 0.5}},
               .monomials = {{0, 0, 0},
                             {1, 0, 0},
                             {0, 1, 0},
                             {0, 0, 1},
                             {2, 0, 0},
                             {0, 2, 0},
                             {0, 0, 2},
                             {1, 1, 0},
                             {0, 1, 1},
                             {1, 0, 1}},
               .points = {{{kNear, kNear, kNear}, 1.0 / 24},
                          {{kFar, kNear, kNear}, 1.0 / 24},
                          {{kNear, kFar, kNear}, 1.0 / 24},
                          {{kNear, kNear, kFar}, 1.0 / 24}},
               // A uniform flux loads the edge middles only.
               .faces = {{{1, 0}, {2, 0}, {3, 0}, {5, kThird}, {8, kThird}, {9, kThird}},
                         {{0, 0}, {2, 0}, {3, 0}, {6, kThird}, {7, kThird}, {9, kThird}},
                         {{0, 0}, {1, 0}, {3, 0}, {4, kThird}, {7, kThird}, {8, kThird}},
                         {{0, 0}, {1, 0}, {2, 0}, {4, kThird}, {5, kThird}, {6, kThird}}},
               .sides = tetrahedron_sides()})
{
}

LinearHexahedron::LinearHexahedron(HexahedronStrain strain)
    : Element({.dimension = 3,
               .order = 1,
               .nodes = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}},
               .monomials = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1}, {1, 1, 1}},
               .points = {{{kLow, kLow, kLow}, 0.125},
                          {{kHigh, kLow, kLow}, 0.125},
                          {{kLow, kHigh, kLow}, 0.125},
                          {{kHigh, kHigh, kLow}, 0.125},
                          {{kLow, kLow, kHigh}, 0.125},
                          {{kHigh, kLow, kHigh}, 0.125},
                          {{kLow, kHigh, kHigh}, 0.125},
                          {{kHigh, kHigh, kHigh}, 0.125}},
               .faces = {{{0, 0.25}, {3, 0.25}, {4, 0.25}, {7, 0.25}},
                         {{1, 0.25}, {2, 0.25}, {5, 0.25}, {6, 0.25}},
                         {{0, 0.25}, {1, 0.25}, {4, 0.25}, {5, 0.25}},
                         {{2, 0.25}, {3, 0.25}, {6, 0.25}, {7, 0.25}},
                         {{0, 0.25}, {1, 0.25}, {2, 0.25}, {3, 0.25}},
                         {{4, 0.25}, {5, 0.25}, {6, 0.25}, {7, 0.25}}},
               .sides = hexahedron_sides()}),
      strain_(strain)
{
}

namespace
{

/// Three-point Gauss rule on [0, 1] along each axis.
std::vector<QuadraturePoint> three_points_per_axis()
{
    constexpr double kOffset = 0.3872983346207417; // sqrt(3 / 5) / 2
    constexpr std::array<std::array<double, 2>, 3> rule{
        {{0.5 - kOffset, 5.0 / 18}, {0.5, 8.0 / 18}, {0.5 + kOffset, 5.0 / 18}}};
    std::vector<QuadraturePoint> out;
    for (const auto& [z, wz] : rule)
    {
        for (const auto& [y, wy] : rule)
        {
            for (const auto& [x, wx] : rule)
                out.push_back({{x, y, z}, wx * wy * wz});
        }
    }
    return out;
}

/// The shares of a uniform flux on a square of eight nodes, corners first.
Face eight_node_face(const std::array<int, 8>& node)
{
    Face out;
    for (int a = 0; a < 8; ++a)
        out.push_back({node[a], a < 4 ? -1.0 / 12 : kThird});
    return out;
}

} // namespace

QuadraticHexahedron::QuadraticHexahedron()
    : Element({.dimension = 3,
               .order = 2,
               .nodes = {{0, 0, 0},   {1, 0, 0},   {1, 1, 0},   {0, 1, 0},   {0, 0, 1},   {1, 0, 1},   {1, 1, 1},
                         {0, 1, 1},   {0.5, 0, 0}, {1, 0.5, 0}, {0.5, 1, 0}, {0, 0.5, 0}, {0.5, 0, 1}, {1, 0.5, 1},
                         {0.5, 1, 1}, {0, 0.5, 1}, {0, 0, 0.5}, {1, 0, 0.5}, {1, 1, 0.5}, {0, 1, 0.5}},
               .monomials = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1},
                             {1, 1, 1}, {2, 0, 0}, {2, 1, 0}, {2, 0, 1}, {2, 1, 1}, {0, 2, 0}, {1, 2, 0},
                             {0, 2, 1}, {1, 2, 1}, {0, 0, 2}, {1, 0, 2}, {0, 1, 2}, {1, 1, 2}},
               .points = three_points_per_axis(),
               .faces = {eight_node_face({0, 3, 7, 4, 11, 19, 15, 16}), eight_node_face({1, 2, 6, 5, 9, 18, 13, 17}),
                         eight_node_face({0, 1, 5, 4, 8, 17, 12, 16}), eight_node_face({3, 2, 6, 7, 10, 18, 14, 19}),
                         eight_node_face({0, 1, 2, 3, 8, 9, 10, 11}), eight_node_face({4, 5, 6, 7, 12, 13, 14, 15})},
               .sides = hexahedron_sides()})
{
}

bool integrate(const Element& element, std::span<const Vec3> position,
               const std::function<void(std::span<const Vec3>, double)>& visit)
{
    const std::size_t size = position.size();
    std::vector<Vec3> local(size);
    std::vector<Vec3> gradient(size);
    for (const QuadraturePoint& point : element.points())
    {
        element.gradients(point.at, local);
        const auto [dual, measure] = jacobian(element.dimension(), position, local);
        if (!(measure > 0))
            return false;
        for (std::size_t a = 0; a < size; ++a)
            gradient[a] = dual[0] * local[a][0] + dual[1] * local[a][1] + dual[2] * local[a][2];
        visit(gradient, point.weight * measure);
    }
    return true;
}

bool internal::integrate_enhanced(const LinearHexahedron& element, std::span<const Vec3> position,
                                  const std::function<void(std::span<const Vec3>, double)>& visit)
{
    std::array<Vec3, 8> local;
    element.gradients({0.5, 0.5, 0.5}, local);
    const auto center = jacobian(3, position, local);
    if (!(center.measure > 0) || !std::isfinite(center.measure))
        return false;

    // Simo & Rifai (1990): freeze the gradient directions at the center.
    // Dividing by det J at the integration point cancels the volume factor,
    // so even on a warped cell the modes do no work against constant stress.
    std::size_t index = 0;
    return integrate(element, position, [&](std::span<const Vec3> gradient, double volume) {
        const auto& point = element.points()[index++];
        const double ratio = center.measure * point.weight / volume;
        std::array<Vec3, 11> augmented;
        std::ranges::copy(gradient, augmented.begin());
        for (int r = 0; r < 3; ++r)
            augmented[8 + r] = center.dual[r] * ((2 * point.at[r] - 1) * ratio);
        visit(augmented, volume);
    });
}

std::optional<internal::PointLocation> internal::PointLocation::find(const Element& element,
                                                                     std::span<const Vec3> position, const Vec3& point)
{
    constexpr int kSteps = 30; // one is enough where the edges are straight
    constexpr double kConverged = 1e-13;
    const std::size_t size = position.size();
    std::vector<Vec3> local(size);
    std::vector<double> value(size);
    Vec3 at;
    for (const Vec3& corner : element.nodes())
        at = at + corner / static_cast<double>(size);
    for (int step = 0; step < kSteps; ++step)
    {
        element.values(at, value);
        element.gradients(at, local);
        Vec3 gap = point;
        for (std::size_t a = 0; a < size; ++a)
            gap = gap - position[a] * value[a];
        const auto [dual, measure] = jacobian(element.dimension(), position, local);
        if (!(measure > 0))
            return std::nullopt;
        const Vec3 move(dual[0].dot(gap), dual[1].dot(gap), dual[2].dot(gap));
        at = at + move;
        if (move.norm() > kConverged)
            continue;
        // Convergence of the tangential step alone also accepts points off the element.
        if (element.dimension() == 1 && gap.norm() > kEdgeSlack * measure)
            return std::nullopt;
        const Vec3 normal = dual[0].cross(dual[1]);
        if (element.dimension() == 2 && std::abs(gap.dot(normal)) * measure > kEdgeSlack * std::sqrt(measure))
            return std::nullopt;
        if (!element.contains(at))
            return std::nullopt;

        // A thin element can amplify roundoff in its reference coordinates.
        // Propagate the physical coordinate scales through each side gradient.
        // In particular, tangential length alone gives no slack normal to a flat face.
        constexpr double kRoundoff = 32 * std::numeric_limits<double>::epsilon();
        Vec3 extent;
        for (const auto& node : position)
        {
            for (int d = 0; d < 3; ++d)
                extent[d] = std::max(extent[d], std::abs(node[d] - position[0][d]));
        }
        const auto tolerance = [&](const Vec3& gradient) {
            double scale = 0;
            for (int d = 0; d < 3; ++d)
                scale += extent[d] * std::abs(gradient[d]);
            return kRoundoff * scale;
        };
        const bool on_surface = element.dimension() != 2 || std::abs(gap.dot(normal)) <= tolerance(normal);
        const bool on_line = element.dimension() != 1 || gap.cross(dual[0]).norm() <= kRoundoff;
        const bool within = std::ranges::all_of(element.table_.sides, [&](const Side& side) {
            Vec3 gradient;
            for (int d = 0; d < element.dimension(); ++d)
                gradient = gradient + dual[d] * side.normal[d];
            return side.normal.dot(at) + side.offset >= -std::max(kRoundoff, tolerance(gradient));
        });
        return PointLocation{at, on_line && on_surface && within};
    }
    return std::nullopt;
}

std::optional<Vec3> locate(const Element& element, std::span<const Vec3> position, const Vec3& point)
{
    const auto location = internal::PointLocation::find(element, position, point);
    if (!location)
        return std::nullopt;
    return location->at;
}

} // namespace ATV::cpu::fem
