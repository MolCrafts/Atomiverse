/// @file tests/cpu/finite_element/test_element.cpp
/// @brief Unit tests of the elements (cpu/finite_element/element.h): shape
///        functions, quadrature rules and faces against exact polynomials,
///        and `integrate` against an affine map.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <vector>

#include "atomiverse/cpu/finite_element/element.h"

using ATV::Vec3;
using namespace ATV::cpu::fem;

namespace {

/// The field interpolated from its node values has the exact gradient when the
/// field is a polynomial of the order of the element.
void expect_gradients_exact(const Element& element) {
    const double q = element.order() == 2 ? 1 : 0;
    const auto field = [&](const Vec3& p) {
        const double x = p.x(), y = p.y(), z = p.z();
        return 1 + 2 * x - 3 * y + 5 * z
               + q
                     * (x * x - 2 * y * y + 3 * z * z + 4 * x * y - 5 * y * z
                        + 6 * x * z);
    };
    const auto exact = [&](const Vec3& p) {
        const double x = p.x(), y = p.y(), z = p.z();
        return Vec3(2 + q * (2 * x + 4 * y + 6 * z),
                    -3 + q * (-4 * y + 4 * x - 5 * z),
                    5 + q * (6 * z - 5 * y + 6 * x));
    };
    std::vector<Vec3> gradient(element.nodes().size());
    for (const Vec3& at :
         {Vec3(0, 0, 0), Vec3(0.1, 0.2, 0.3), Vec3(0.6, 0.1, 0.05)}) {
        element.gradients(at, gradient);
        Vec3 sum;
        for (std::size_t a = 0; a < gradient.size(); ++a)
            sum = sum + gradient[a] * field(element.nodes()[a]);
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(sum[d], exact(at)[d], 1e-13);
    }
}

/// ∫ x^i y^j z^k over the reference tetrahedron = i! j! k! / (i + j + k + 3)!
/// for the degree of a product of two gradients.
void expect_points_exact(const Element& element) {
    const int degree = 2 * (element.order() - 1);
    for (int i = 0; i <= degree; ++i)
        for (int j = 0; i + j <= degree; ++j)
            for (int k = 0; i + j + k <= degree; ++k) {
                double sum = 0;
                for (const auto& [at, weight] : element.points())
                    sum += weight * std::pow(at.x(), i) * std::pow(at.y(), j)
                           * std::pow(at.z(), k);
                EXPECT_NEAR(sum,
                            std::tgamma(i + 1) * std::tgamma(j + 1)
                                * std::tgamma(k + 1)
                                / std::tgamma(i + j + k + 4),
                            1e-15)
                    << i << j << k;
            }
}

/// The shares of face f do the work of a uniform flux on every polynomial of
/// the order of the element; f is the face where barycentric coordinate f is
/// zero.
void expect_faces_exact(const Element& element) {
    ASSERT_EQ(element.faces().size(), 4u);
    for (int f = 0; f < 4; ++f) {
        double total = 0;
        std::array<double, 4> first{};
        std::array<std::array<double, 4>, 4> second{};
        for (const auto& [node, share] : element.faces()[f]) {
            const Vec3& at = element.nodes()[node];
            const std::array<double, 4> l{1 - at.x() - at.y() - at.z(), at.x(),
                                          at.y(), at.z()};
            EXPECT_EQ(l[f], 0);
            total += share;
            for (int i = 0; i < 4; ++i) {
                first[i] += share * l[i];
                for (int j = 0; j < 4; ++j)
                    second[i][j] += share * l[i] * l[j];
            }
        }
        EXPECT_NEAR(total, 1, 1e-15);
        for (int i = 0; i < 4; ++i) {
            EXPECT_NEAR(first[i], i == f ? 0 : 1.0 / 3, 1e-15);
            for (int j = 0; element.order() == 2 && j < 4; ++j)
                EXPECT_NEAR(second[i][j],
                            i == f || j == f ? 0 : (i == j ? 2 : 1) / 12.0,
                            1e-15);
        }
    }
}

} // namespace

TEST(LinearTetrahedron, GradientsReproduceLinearField) {
    expect_gradients_exact(LinearTetrahedron{});
}

TEST(LinearTetrahedron, PointsIntegrateConstants) {
    expect_points_exact(LinearTetrahedron{});
}

TEST(LinearTetrahedron, FacesShareUniformFlux) {
    expect_faces_exact(LinearTetrahedron{});
}

TEST(QuadraticTetrahedron, GradientsReproduceQuadraticField) {
    expect_gradients_exact(QuadraticTetrahedron{});
}

TEST(QuadraticTetrahedron, PointsIntegrateQuadratics) {
    expect_points_exact(QuadraticTetrahedron{});
}

TEST(QuadraticTetrahedron, FacesShareUniformFlux) {
    expect_faces_exact(QuadraticTetrahedron{});
}

TEST(Element, IntegrateMapsGradientsAndVolume) {
    // Edges a, b, c from the origin corner: volume = a · (b × c) / 6 = 4.
    const Vec3 origin(1, -2, 3), a(2, 0, 0), b(1, 3, 0), c(-1, 1, 4);
    const std::array<Vec3, 4> position{origin, origin + a, origin + b,
                                       origin + c};
    double total = 0;
    ASSERT_TRUE(integrate(LinearTetrahedron{}, position,
                          [&](std::span<const Vec3> gradient, double volume) {
                              total += volume;
                              // Σ_a x_a ⊗ ∇N_a is the identity.
                              for (int i = 0; i < 3; ++i)
                                  for (int j = 0; j < 3; ++j) {
                                      double sum = 0;
                                      for (int n = 0; n < 4; ++n)
                                          sum +=
                                              position[n][i] * gradient[n][j];
                                      EXPECT_NEAR(sum, i == j, 1e-14);
                                  }
                          }));
    EXPECT_NEAR(total, 4, 1e-14);
}

TEST(Element, IntegrateRejectsFlatAndInvertedElements) {
    const auto accepted = [](const std::array<Vec3, 4>& position) {
        return integrate(LinearTetrahedron{}, position,
                         [](std::span<const Vec3>, double) {});
    };
    EXPECT_FALSE(accepted({{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}}}));
    EXPECT_FALSE(accepted({{{0, 0, 0}, {0, 1, 0}, {1, 0, 0}, {0, 0, 1}}}));
}
