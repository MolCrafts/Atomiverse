#include "atomiverse/cpu/finite_element/element.h"

#include <array>
#include <vector>

namespace ATV::cpu::fem {

namespace {

/// Gradients of the barycentric coordinates L0 … L3.
const std::array<Vec3, 4> kCornerGradient{
    {{-1, -1, -1}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};

/// Corners of the edges, in the order of the quadratic nodes 4 … 9.
constexpr std::array<std::array<int, 2>, 6> kEdge{
    {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}}};

constexpr double kThird = 1.0 / 3;

} // namespace

std::span<const Vec3> LinearTetrahedron::nodes() const {
    static const std::array<Vec3, 4> nodes{
        {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    return nodes;
}

std::span<const QuadraturePoint> LinearTetrahedron::points() const {
    static const std::array<QuadraturePoint, 1> points{
        {{{0.25, 0.25, 0.25}, 1.0 / 6}}};
    return points;
}

std::span<const Face> LinearTetrahedron::faces() const {
    static constexpr std::array<FaceNode, 3> nodes[4] = {
        {{{1, kThird}, {2, kThird}, {3, kThird}}},
        {{{0, kThird}, {2, kThird}, {3, kThird}}},
        {{{0, kThird}, {1, kThird}, {3, kThird}}},
        {{{0, kThird}, {1, kThird}, {2, kThird}}}};
    static constexpr std::array<Face, 4> faces{nodes[0], nodes[1], nodes[2],
                                               nodes[3]};
    return faces;
}

void LinearTetrahedron::gradients(const Vec3&, std::span<Vec3> out) const {
    for (int a = 0; a < 4; ++a)
        out[a] = kCornerGradient[a];
}

std::span<const Vec3> QuadraticTetrahedron::nodes() const {
    static const std::array<Vec3, 10> nodes{{{0, 0, 0},
                                             {1, 0, 0},
                                             {0, 1, 0},
                                             {0, 0, 1},
                                             {0.5, 0, 0},
                                             {0.5, 0.5, 0},
                                             {0, 0.5, 0},
                                             {0, 0, 0.5},
                                             {0.5, 0, 0.5},
                                             {0, 0.5, 0.5}}};
    return nodes;
}

std::span<const QuadraturePoint> QuadraticTetrahedron::points() const {
    // Four-point rule of degree 2: a = (5 - sqrt 5) / 20.
    constexpr double a = 0.1381966011250105, b = 1 - 3 * a;
    static const std::array<QuadraturePoint, 4> points{{{{a, a, a}, 1.0 / 24},
                                                        {{b, a, a}, 1.0 / 24},
                                                        {{a, b, a}, 1.0 / 24},
                                                        {{a, a, b}, 1.0 / 24}}};
    return points;
}

std::span<const Face> QuadraticTetrahedron::faces() const {
    // A uniform flux loads the edge middles only.
    static constexpr std::array<FaceNode, 6> nodes[4] = {
        {{{1, 0}, {2, 0}, {3, 0}, {5, kThird}, {8, kThird}, {9, kThird}}},
        {{{0, 0}, {2, 0}, {3, 0}, {6, kThird}, {7, kThird}, {9, kThird}}},
        {{{0, 0}, {1, 0}, {3, 0}, {4, kThird}, {7, kThird}, {8, kThird}}},
        {{{0, 0}, {1, 0}, {2, 0}, {4, kThird}, {5, kThird}, {6, kThird}}}};
    static constexpr std::array<Face, 4> faces{nodes[0], nodes[1], nodes[2],
                                               nodes[3]};
    return faces;
}

void QuadraticTetrahedron::gradients(const Vec3& at,
                                     std::span<Vec3> out) const {
    // N = L (2 L - 1) at a corner and 4 Li Lj on an edge.
    const std::array<double, 4> l{1 - at.x() - at.y() - at.z(), at.x(), at.y(),
                                  at.z()};
    for (int a = 0; a < 4; ++a)
        out[a] = kCornerGradient[a] * (4 * l[a] - 1);
    for (int e = 0; e < 6; ++e) {
        const auto [i, j] = kEdge[e];
        out[4 + e] =
            (kCornerGradient[j] * l[i] + kCornerGradient[i] * l[j]) * 4;
    }
}

bool integrate(
    const Element& element, std::span<const Vec3> position,
    const std::function<void(std::span<const Vec3>, double)>& visit) {
    const std::size_t size = position.size();
    std::vector<Vec3> local(size), gradient(size);
    for (const QuadraturePoint& point : element.points()) {
        element.gradients(point.at, local);
        std::array<Vec3, 3> tangent; // tangent[r] = dx / d(reference r)
        for (std::size_t a = 0; a < size; ++a)
            for (int r = 0; r < 3; ++r)
                tangent[r] = tangent[r] + position[a] * local[a][r];
        const std::array<Vec3, 3> dual{tangent[1].cross(tangent[2]),
                                       tangent[2].cross(tangent[0]),
                                       tangent[0].cross(tangent[1])};
        const double det = tangent[0].dot(dual[0]);
        if (!(det > 0))
            return false;
        for (std::size_t a = 0; a < size; ++a)
            gradient[a] = (dual[0] * local[a][0] + dual[1] * local[a][1]
                           + dual[2] * local[a][2])
                          / det;
        visit(gradient, point.weight * det);
    }
    return true;
}

} // namespace ATV::cpu::fem
