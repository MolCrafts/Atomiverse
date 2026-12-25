/// @file element.h
/// @brief How a field varies inside an element: shape functions on a reference
///        tetrahedron, quadrature points and faces.
#pragma once

#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "mesh.h"

namespace fem_example {

struct QuadraturePoint {
    Vec at;
    double weight; ///< the weights add up to the reference volume, 1/6
};

/// @brief A node of a flat face and its share of a uniform flux.
struct FaceNode {
    int node;
    double share;
};

/// @brief A tetrahedral element. It knows nothing of weak forms or solvers.
///
/// The reference corners are (0,0,0), (1,0,0), (0,1,0) and (0,0,1).
class Element {
  public:
    static constexpr int kFaces = 4;

    virtual ~Element() = default;

    /// Degree of the shape functions.
    virtual int order() const = 0;
    /// Node positions; the four corners come first.
    virtual std::span<const Vec> reference_nodes() const = 0;
    /// Points that integrate a product of two shape-function gradients exactly
    /// on an element with straight edges.
    virtual std::span<const QuadraturePoint> quadrature() const = 0;
    /// @brief Write the gradient of every shape function at a reference point.
    virtual void gradients(const Vec& at, std::span<Vec> out) const = 0;
    /// @param face 0 ≤ face < kFaces.
    virtual std::span<const FaceNode> face(int face) const = 0;

    int nodes() const { return static_cast<int>(reference_nodes().size()); }
};

/// Gradients of the barycentric coordinates L0 … L3.
inline constexpr std::array<Vec, 4> kCornerGradient{
    {{-1, -1, -1}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};

/// @brief Four nodes; the gradient is constant.
class LinearTetrahedron final : public Element {
  public:
    int order() const override { return 1; }
    std::span<const Vec> reference_nodes() const override { return kNodes; }
    std::span<const QuadraturePoint> quadrature() const override {
        return kPoints;
    }
    void gradients(const Vec&, std::span<Vec> out) const override {
        for (int a = 0; a < 4; ++a)
            out[a] = kCornerGradient[a];
    }
    std::span<const FaceNode> face(int face) const override {
        return kFace[face];
    }

  private:
    static constexpr std::array<Vec, 4> kNodes{
        {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    static constexpr std::array<QuadraturePoint, 1> kPoints{
        {{{0.25, 0.25, 0.25}, 1.0 / 6}}};
    static constexpr double kThird = 1.0 / 3;
    static constexpr FaceNode kFace[kFaces][3] = {
        {{1, kThird}, {2, kThird}, {3, kThird}},
        {{0, kThird}, {2, kThird}, {3, kThird}},
        {{0, kThird}, {1, kThird}, {3, kThird}},
        {{0, kThird}, {1, kThird}, {2, kThird}}};
};

/// @brief Ten nodes: the corners, then the middles of the edges 01, 12, 02,
///        03, 13 and 23 (the order of VTK). The gradient is linear.
class QuadraticTetrahedron final : public Element {
  public:
    int order() const override { return 2; }
    std::span<const Vec> reference_nodes() const override { return kNodes; }
    std::span<const QuadraturePoint> quadrature() const override {
        return kPoints;
    }
    /// N = L (2 L − 1) at a corner and 4 Li Lj on an edge.
    void gradients(const Vec& at, std::span<Vec> out) const override {
        const std::array<double, 4> l{1 - at[0] - at[1] - at[2], at[0], at[1],
                                      at[2]};
        for (int d = 0; d < 3; ++d) {
            for (int a = 0; a < 4; ++a)
                out[a][d] = (4 * l[a] - 1) * kCornerGradient[a][d];
            for (int e = 0; e < 6; ++e) {
                const auto [i, j] = kEdge[e];
                out[4 + e][d] = 4
                                * (l[i] * kCornerGradient[j][d]
                                   + l[j] * kCornerGradient[i][d]);
            }
        }
    }
    std::span<const FaceNode> face(int face) const override {
        return kFace[face];
    }

  private:
    static constexpr std::array<std::array<int, 2>, 6> kEdge{
        {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}}};
    static constexpr std::array<Vec, 10> kNodes{{{0, 0, 0},
                                                 {1, 0, 0},
                                                 {0, 1, 0},
                                                 {0, 0, 1},
                                                 {0.5, 0, 0},
                                                 {0.5, 0.5, 0},
                                                 {0, 0.5, 0},
                                                 {0, 0, 0.5},
                                                 {0.5, 0, 0.5},
                                                 {0, 0.5, 0.5}}};
    /// Degree 2: (5 ∓ √5) / 20.
    static constexpr double kA = 0.1381966011250105, kB = 1 - 3 * kA;
    static constexpr std::array<QuadraturePoint, 4> kPoints{
        {{{kA, kA, kA}, 1.0 / 24},
         {{kB, kA, kA}, 1.0 / 24},
         {{kA, kB, kA}, 1.0 / 24},
         {{kA, kA, kB}, 1.0 / 24}}};
    /// A uniform flux loads the edge middles only.
    static constexpr double kThird = 1.0 / 3;
    static constexpr FaceNode kFace[kFaces][6] = {
        {{1, 0}, {2, 0}, {3, 0}, {5, kThird}, {8, kThird}, {9, kThird}},
        {{0, 0}, {2, 0}, {3, 0}, {6, kThird}, {7, kThird}, {9, kThird}},
        {{0, 0}, {1, 0}, {3, 0}, {4, kThird}, {7, kThird}, {8, kThird}},
        {{0, 0}, {1, 0}, {2, 0}, {4, kThird}, {5, kThird}, {6, kThird}}};
};

/// @brief Call `visit(gradients, volume)` at each quadrature point of a mesh
///        element: gradients in space [1/m] and the volume it stands for [m³].
/// @throws std::invalid_argument for an unknown node or a flat or inverted
///         element.
template <typename Visit>
void integrate(const ATV::cpu::Frame& frame, const Element& element, int row,
               Visit&& visit) {
    const auto nodes = frame.span(kElementNodes);
    const std::string where = "element " + std::to_string(row);
    const int count = frame.block("nodes").rows();
    std::vector<Vec> corner(element.nodes()), local(element.nodes()),
        gradient(element.nodes());
    for (int a = 0; a < element.nodes(); ++a) {
        const int n = nodes(row, a);
        if (n < 0 || n >= count)
            throw std::invalid_argument(
                where + " names node " + std::to_string(n)
                + ", but the mesh has " + std::to_string(count) + " nodes");
        for (int d = 0; d < 3; ++d)
            corner[a][d] = frame.span(kPosition[d])[n];
    }
    const auto cross = [](const Vec& a, const Vec& b) {
        return Vec{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                   a[0] * b[1] - a[1] * b[0]};
    };
    for (const QuadraturePoint& point : element.quadrature()) {
        element.gradients(point.at, local);
        std::array<Vec, 3> tangent{}; // tangent[r] = dx / dξ_r
        for (int a = 0; a < element.nodes(); ++a)
            for (int r = 0; r < 3; ++r)
                for (int d = 0; d < 3; ++d)
                    tangent[r][d] += local[a][r] * corner[a][d];
        const std::array<Vec, 3> dual{cross(tangent[1], tangent[2]),
                                      cross(tangent[2], tangent[0]),
                                      cross(tangent[0], tangent[1])};
        const double det = tangent[0][0] * dual[0][0]
                           + tangent[0][1] * dual[0][1]
                           + tangent[0][2] * dual[0][2];
        if (!(det > 0))
            throw std::invalid_argument(
                where
                + " is flat or inverted; order its nodes so that its "
                  "volume is positive");
        for (int a = 0; a < element.nodes(); ++a)
            for (int d = 0; d < 3; ++d)
                gradient[a][d] =
                    (local[a][0] * dual[0][d] + local[a][1] * dual[1][d]
                     + local[a][2] * dual[2][d])
                    / det;
        visit(std::span<const Vec>(gradient), point.weight * det);
    }
}

} // namespace fem_example
