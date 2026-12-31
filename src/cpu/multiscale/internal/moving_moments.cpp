#include "atomiverse/cpu/multiscale/internal/moving_moments.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::multiscale::internal
{
namespace
{

// A near-parallel pair of edges can lose ten digits in a determinant.
// Retain the low parts through subtraction, interpolation and area evaluation.
struct Expanded
{
    double hi = 0, lo = 0;

    bool operator==(const Expanded&) const = default;
    [[nodiscard]] long double value() const { return static_cast<long double>(hi) + lo; }
};

Expanded sum(double a, double b)
{
    const double total = a + b;
    const double other = total - a;
    return {total, (a - (total - other)) + (b - other)};
}

Expanded operator+(Expanded a, Expanded b)
{
    const auto s = sum(a.hi, b.hi);
    return sum(s.hi, s.lo + (a.lo + b.lo));
}

Expanded operator-(Expanded a, Expanded b) { return a + Expanded{-b.hi, -b.lo}; }

Expanded operator*(Expanded a, Expanded b)
{
    const double product = a.hi * b.hi;
    return sum(product, std::fma(a.hi, b.hi, -product) + (a.lo * b.hi + a.hi * b.lo));
}

struct Edge
{
    Expanded x, y;
};

Expanded cross(Edge a, Edge b) { return a.x * b.y - a.y * b.x; }

// Quadratic Bernstein coefficients of the signed area swept by two linear vectors.
struct Area
{
    Expanded start, middle, finish;

    [[nodiscard]] Expanded at(long double s) const
    {
        const auto time = static_cast<double>(s);
        const Expanded t{time, static_cast<double>(s - time)};
        const Expanded r = Expanded{1} - t;
        return (start * r + middle * t) * r + (middle * r + finish * t) * t;
    }

    [[nodiscard]] bool resolved(long double lo, long double hi) const
    {
        const long double a = at(lo).value();
        const long double c = at(hi).value();
        const long double b = 2 * at((lo + hi) / 2).value() - (a + c) / 2;
        return a > 0 && 8 * std::min({a, b, c}) >= std::max({a, b, c});
    }
};

using Track = std::array<Edge, 2>;

Area area(const Track& a, const Track& b, Expanded orientation)
{
    return {cross(a[0], b[0]) * orientation, (cross(a[0], b[1]) + cross(a[1], b[0])) * Expanded{0.5} * orientation,
            cross(a[1], b[1]) * orientation};
}

// For a Q1 coordinate u the distances in area units from its two opposite
// sides are x = u G and y = (1-u)(G+e), with G the Jacobian at u=0 and
// e its change across the face. Select the positive-Jacobian root in odds
// u/(1-u), using its reciprocal when the other expression would cancel.
long double coordinate(Expanded x, Expanded y, Expanded e)
{
    const long double b = (x - y + e).value();
    const long double root = std::sqrt(b * b + 4 * x.value() * y.value());
    return b >= 0 ? (root + b) / (root + b + 2 * y.value()) : 2 * x.value() / (root - b + 2 * x.value());
}

using Row = std::array<long double, 4>;

struct Face
{
    std::size_t count{};
    std::array<Area, 4> edges, corners;
    std::array<std::array<long double, 3>, 4> offset0{}, offset1{};

    [[nodiscard]] std::pair<Row, long double> sample(long double s) const
    {
        Row h{};
        const auto a = corners[0].at(s);
        if (count == 3)
        {
            for (std::size_t i = 0; i < 3; ++i)
                h[i] = edges[(i + 1) % 3].at(s).value() / a.value();
        }
        else
        {
            const long double u = coordinate(edges[3].at(s), edges[1].at(s), corners[1].at(s) - a);
            const long double v = coordinate(edges[0].at(s), edges[2].at(s), corners[3].at(s) - a);
            h = {(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v};
        }

        long double total = 0;
        for (auto& weight : h)
        {
            if (!(weight >= -1e-13L && weight <= 1 + 1e-13L))
                throw std::invalid_argument("Unresolved inverse on a moving face");
            weight = std::max(weight, 0.0L);
            total += weight;
        }
        if (!(std::abs(total - 1) < 1e-12L))
            throw std::invalid_argument("Invalid moving shape partition");
        std::array<long double, 3> residual{};
        for (std::size_t i = 0; i < count; ++i)
        {
            h[i] /= total;
            for (int d = 0; d < 3; ++d)
                residual[d] += h[i] * std::lerp(offset0[i][d], offset1[i][d], s);
        }
        if (!(std::abs(residual[0]) < 1e-11L && std::abs(residual[1]) < 1e-11L && std::isfinite(residual[2])))
            throw std::invalid_argument("Failed to reconstruct moving projection");
        return {h, residual[2]};
    }
};

// Positive abscissae and weights of the 8- and 16-point Gauss-Legendre rules.
using Point = std::pair<long double, long double>;
constexpr std::array<Point, 4> coarse{{{0.18343464249564980494L, 0.36268378337836198297L},
                                       {0.52553240991632898582L, 0.31370664587788728734L},
                                       {0.79666647741362673959L, 0.22238103445337447054L},
                                       {0.96028985649753623168L, 0.10122853629037625915L}}};
constexpr std::array<Point, 8> fine{{{0.09501250983763744019L, 0.18945061045506849629L},
                                     {0.28160355077925891323L, 0.18260341504492358887L},
                                     {0.45801677765722738634L, 0.16915651939500253819L},
                                     {0.61787624440264374845L, 0.14959598881657673208L},
                                     {0.75540440835500303390L, 0.12462897125553387205L},
                                     {0.86563120238783174388L, 0.09515851168249278481L},
                                     {0.94457502307323257608L, 0.06225352393864789286L},
                                     {0.98940093499164993260L, 0.02715245941175409485L}}};

MovingMoments average(const Face& face, long double lo, long double hi, std::span<const Point> rule)
{
    MovingMoments result;
    const long double mid = (lo + hi) / 2;
    // Pair symmetric abscissae before multiplying by the time. For a constant
    // row on the full step this keeps m1 = m0/2, even for opposing large loads.
    for (auto [x, w] : rule)
    {
        const long double r = (hi - lo) * x / 2;
        const auto [left, left_gap] = face.sample(mid - r);
        const auto [right, right_gap] = face.sample(mid + r);
        for (std::size_t i = 0; i < face.count; ++i)
        {
            const long double mass = w * (right[i] + left[i]) / 2;
            const long double odd = w * r * (right[i] - left[i]) / 2;
            result.m0[i] += mass;
            result.m1[i] += mid * mass + odd;
            result.m2[i] += (mid * mid + r * r) * mass + 2 * mid * odd;
        }
        result.gap += w * (left_gap + right_gap) / 2;
    }
    return result;
}

void integrate(const Face& face, long double lo, long double hi, int depth, MovingMoments& result)
{
    // Both rules can miss a narrow peak. Require bounded variation of each
    // corner determinant on the entire panel, including between samples.
    bool resolved = true;
    for (std::size_t i = 0; i < face.count; ++i)
        resolved = resolved && face.corners[i].resolved(lo, hi);
    if (resolved)
    {
        const auto a = average(face, lo, hi, coarse);
        const auto b = average(face, lo, hi, fine);
        resolved = std::abs(a.gap - b.gap) <= 2e-12L;
        for (std::size_t i = 0; i < face.count; ++i)
        {
            resolved = resolved && std::abs(a.m0[i] - b.m0[i]) <= 2e-14L && std::abs(a.m1[i] - b.m1[i]) <= 2e-14L &&
                       std::abs(a.m2[i] - b.m2[i]) <= 2e-14L;
        }
        if (resolved)
        {
            for (std::size_t i = 0; i < face.count; ++i)
            {
                result.m0[i] += (hi - lo) * b.m0[i];
                result.m1[i] += (hi - lo) * b.m1[i];
                result.m2[i] += (hi - lo) * b.m2[i];
            }
            result.gap += (hi - lo) * b.gap;
            return;
        }
    }
    const long double mid = (lo + hi) / 2;
    if (depth == 24 || !(lo < mid && mid < hi))
        throw std::invalid_argument("Moving face quadrature did not converge");
    integrate(face, lo, mid, depth + 1, result);
    integrate(face, mid, hi, depth + 1, result);
}

} // namespace

MovingMoments polynomial_moments(std::span<const long double> begin, std::span<const long double> end)
{
    const auto n = begin.size();
    if ((n != 3 && n != 4) || n != end.size())
        throw std::invalid_argument("Expected two matching triangle or quadrilateral rows");
    for (auto row : {begin, end})
    {
        long double total = 0;
        for (auto h : row)
        {
            if (!(h >= 0 && h <= 1))
                throw std::invalid_argument("Invalid polynomial shape weight");
            total += h;
        }
        if (!(std::abs(total - 1) < 1e-12L) || (n == 4 && std::abs(row[0] * row[2] - row[1] * row[3]) > 1e-12L))
            throw std::invalid_argument("Invalid polynomial shape row");
    }

    MovingMoments result;
    result.polynomial = true;
    std::ranges::copy(begin, result.begin.begin());
    std::ranges::copy(end, result.end.begin());
    if (n == 4)
    {
        const auto du = (end[1] - begin[1]) + (end[2] - begin[2]);
        const auto dv = (end[2] - begin[2]) + (end[3] - begin[3]);
        const auto c = du * dv;
        result.quadratic = {c, -c, c, -c};
    }
    // H(s) = (1-s)a + s b + c s(s-1). Preserve m1 = m0/2 for a constant weight.
    for (std::size_t i = 0; i < n; ++i)
    {
        const auto a = begin[i];
        const auto b = end[i];
        const auto c = result.quadratic[i];
        result.m0[i] = (a + b) / 2 - c / 6;
        result.m1[i] = a == b && c == 0 ? a / 2 : (a + 2 * b) / 6 - c / 12;
        result.m2[i] = (a + 3 * b) / 12 - c / 20;
    }
    return result;
}

MovingMoments moving_moments(std::span<const Vec3> nodes0, std::span<const Vec3> nodes1, const Vec3& point0,
                             const Vec3& point1, double s0, double s1)
{
    const auto n = nodes0.size();
    if ((n != 3 && n != 4) || n != nodes1.size() || !(0 <= s0 && s0 < s1 && s1 <= 1))
        throw std::invalid_argument("Moving moments require two matching faces and an ordered interval in [0,1]");

    Face face{n};
    std::array<Track, 4> sides{};
    std::array<Track, 4> offsets{};
    bool fixed = true;
    bool translation = true;
    double scale = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            face.offset0[i][d] = static_cast<long double>(point0[d]) - nodes0[i][d];
            face.offset1[i][d] = static_cast<long double>(point1[d]) - nodes1[i][d];
            if (!std::isfinite(face.offset0[i][d]) || !std::isfinite(face.offset1[i][d]))
                throw std::invalid_argument("Nonfinite moving face coordinates");
            if (d < 2)
            {
                // Compare both parts of the differences before rescaling. Matching
                // rounded endpoint weights alone do not prove a constant row.
                fixed = fixed && sum(point0[d], -nodes0[i][d]) == sum(point1[d], -nodes1[i][d]);
                translation = translation && sum(nodes0[i][d], -nodes0[0][d]) == sum(nodes1[i][d], -nodes1[0][d]);
                scale = std::max({scale, std::abs(nodes0[(i + 1) % n][d] - nodes0[i][d]),
                                  std::abs(nodes1[(i + 1) % n][d] - nodes1[i][d])});
            }
        }
    }
    if (!(scale > 0 && std::isfinite(scale)))
        throw std::invalid_argument("Invalid moving face extent");
    const int exponent = std::ilogb(scale);
    const auto edge = [exponent](const Vec3& from, const Vec3& to) {
        const auto component = [exponent](Expanded x) {
            return Expanded{std::scalbn(x.hi, -exponent), std::scalbn(x.lo, -exponent)};
        };
        return Edge{component(sum(to.x(), -from.x())), component(sum(to.y(), -from.y()))};
    };
    for (std::size_t i = 0; i < n; ++i)
    {
        sides[i] = {edge(nodes0[i], nodes0[(i + 1) % n]), edge(nodes1[i], nodes1[(i + 1) % n])};
        offsets[i] = {edge(nodes0[i], point0), edge(nodes1[i], point1)};
    }
    const Expanded sign{cross(sides[n - 1][0], sides[0][0]).value() > 0 ? 1.0 : -1.0};
    for (std::size_t i = 0; i < n; ++i)
    {
        face.corners[i] = area(sides[(i + n - 1) % n], sides[i], sign);
        face.edges[i] = area(sides[i], offsets[i], sign);
    }

    MovingMoments result;
    // Translating triangles and parallelograms have affine local coordinates.
    // A point translating with any face has a constant row.
    bool affine = true;
    if (n == 4)
    {
        for (int d = 0; d < 2; ++d)
            affine = affine && sum(nodes0[0][d], nodes0[2][d]) == sum(nodes0[1][d], nodes0[3][d]);
    }
    if (s0 == 0 && s1 == 1 && (fixed || (translation && affine)))
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!(face.corners[i].start.value() > 0))
                throw std::invalid_argument("Singular or folded translating face");
        }
        const auto begin = face.sample(0).first;
        const auto end = fixed ? begin : face.sample(1).first;
        result = polynomial_moments({begin.data(), n}, {end.data(), n});
        for (std::size_t i = 0; i < n; ++i)
            result.gap += (result.m0[i] - result.m1[i]) * face.offset0[i][2] + result.m1[i] * face.offset1[i][2];
        return result;
    }
    integrate(face, s0, s1, 0, result);
    if (s0 == 0)
        result.begin = face.sample(0).first;
    if (s1 == 1)
        result.end = face.sample(1).first;
    return result;
}

} // namespace ATV::cpu::multiscale::internal
