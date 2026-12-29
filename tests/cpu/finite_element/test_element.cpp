/// @file tests/cpu/finite_element/test_element.cpp
/// @brief Unit tests of the elements (cpu/finite_element/element.h): shape
///        functions, quadrature rules and faces against exact polynomials,
///        and `integrate` against an affine map.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/finite_element/element.h"

using ATV::Vec3;
using namespace ATV::cpu::fem;

namespace
{

// Built with the statics of this file, in no known order with the library's.
const LinearTetrahedron kStaticTetrahedron;
const QuadraticTetrahedron kStaticQuadratic;

/// The field interpolated from its node values has the exact gradient when the
/// field is a polynomial of the order of the element.
void expect_gradients_exact(const Element& element)
{
    const double q = element.order() == 2 ? 1 : 0;
    const auto field = [&](const Vec3& p) {
        const double x = p.x();
        const double y = p.y();
        const double z = p.z();
        return 1 + 2 * x - 3 * y + 5 * z + q * (x * x - 2 * y * y + 3 * z * z + 4 * x * y - 5 * y * z + 6 * x * z);
    };
    const auto exact = [&](const Vec3& p) {
        const double x = p.x();
        const double y = p.y();
        const double z = p.z();
        return Vec3(2 + q * (2 * x + 4 * y + 6 * z), -3 + q * (-4 * y + 4 * x - 5 * z),
                    5 + q * (6 * z - 5 * y + 6 * x));
    };
    std::vector<Vec3> gradient(element.nodes().size());
    for (const Vec3& at : {Vec3(0, 0, 0), Vec3(0.1, 0.2, 0.3), Vec3(0.6, 0.1, 0.05)})
    {
        element.gradients(at, gradient);
        Vec3 sum;
        for (std::size_t a = 0; a < gradient.size(); ++a)
            sum = sum + gradient[a] * field(element.nodes()[a]);
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(sum[d], exact(at)[d], 1e-13);
    }
}

/// The interpolated field equals a polynomial of the order of the element.
void expect_values_exact(const Element& element, const Vec3& at)
{
    const auto field = [&](const Vec3& p) {
        const double x = p.x();
        const double y = p.y();
        const double z = p.z();
        return 1 + 2 * x - 3 * y + 5 * z + (element.order() == 2 ? x * x - 2 * y * y + 4 * x * y - 5 * y * z : 0);
    };
    std::vector<double> value(element.nodes().size());
    element.values(at, value);
    double sum = 0;
    for (std::size_t a = 0; a < value.size(); ++a)
        sum += value[a] * field(element.nodes()[a]);
    EXPECT_NEAR(sum, field(at), 1e-14);
}

/// ∫ x^i y^j z^k over the reference tetrahedron = i! j! k! / (i + j + k + 3)!
/// for the degree of a product of two gradients.
void expect_points_exact(const Element& element)
{
    const int degree = 2 * (element.order() - 1);
    for (int i = 0; i <= degree; ++i)
    {
        for (int j = 0; i + j <= degree; ++j)
        {
            for (int k = 0; i + j + k <= degree; ++k)
            {
                double sum = 0;
                for (const auto& [at, weight] : element.points())
                    sum += weight * std::pow(at.x(), i) * std::pow(at.y(), j) * std::pow(at.z(), k);
                EXPECT_NEAR(sum,
                            std::tgamma(i + 1) * std::tgamma(j + 1) * std::tgamma(k + 1) / std::tgamma(i + j + k + 4),
                            1e-15)
                    << i << j << k;
            }
        }
    }
}

/// The shares of face f do the work of a uniform flux on every polynomial of
/// the order of the element; f is the face where barycentric coordinate f is
/// zero.
void expect_faces_exact(const Element& element)
{
    ASSERT_EQ(element.faces().size(), 4u);
    for (int f = 0; f < 4; ++f)
    {
        double total = 0;
        std::array<double, 4> first{};
        std::array<std::array<double, 4>, 4> second{};
        for (const auto& [node, share] : element.faces()[f])
        {
            const Vec3& at = element.nodes()[node];
            const std::array<double, 4> l{1 - at.x() - at.y() - at.z(), at.x(), at.y(), at.z()};
            EXPECT_EQ(l[f], 0);
            total += share;
            for (int i = 0; i < 4; ++i)
            {
                first[i] += share * l[i];
                for (int j = 0; j < 4; ++j)
                    second[i][j] += share * l[i] * l[j];
            }
        }
        EXPECT_NEAR(total, 1, 1e-15);
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_NEAR(first[i], i == f ? 0 : 1.0 / 3, 1e-15);
            for (int j = 0; element.order() == 2 && j < 4; ++j)
                EXPECT_NEAR(second[i][j], i == f || j == f ? 0 : (i == j ? 2 : 1) / 12.0, 1e-15);
        }
    }
}

} // namespace

TEST(LinearSegment, ValuesReproduceLinearField) { expect_values_exact(LinearSegment{}, Vec3(0.3, 0, 0)); }

TEST(LinearSegment, ContainsItsEndsOnly)
{
    EXPECT_TRUE(LinearSegment{}.contains({0, 0, 0}));
    EXPECT_TRUE(LinearSegment{}.contains({1, 0, 0}));
    EXPECT_FALSE(LinearSegment{}.contains({1.01, 0, 0}));
    EXPECT_FALSE(LinearSegment{}.contains({-0.01, 0, 0}));
}

TEST(LinearTetrahedron, ValuesReproduceLinearField) { expect_values_exact(LinearTetrahedron{}, Vec3(0.1, 0.2, 0.3)); }

TEST(LinearTetrahedron, ContainsStopsAtEveryFace)
{
    const LinearTetrahedron element;
    EXPECT_TRUE(element.contains({0.25, 0.25, 0.25}));
    for (const Vec3& at : {Vec3(-0.01, 0.2, 0.2), Vec3(0.2, -0.01, 0.2), Vec3(0.2, 0.2, -0.01), Vec3(0.4, 0.4, 0.21)})
        EXPECT_FALSE(element.contains(at));
}

TEST(LinearTetrahedron, GradientsReproduceLinearField) { expect_gradients_exact(LinearTetrahedron{}); }

TEST(LinearTetrahedron, PointsIntegrateConstants) { expect_points_exact(LinearTetrahedron{}); }

TEST(LinearTetrahedron, FacesShareUniformFlux) { expect_faces_exact(LinearTetrahedron{}); }

TEST(QuadraticTetrahedron, ValuesReproduceQuadraticField)
{
    expect_values_exact(QuadraticTetrahedron{}, Vec3(0.1, 0.2, 0.3));
}

TEST(QuadraticTetrahedron, GradientsReproduceQuadraticField) { expect_gradients_exact(QuadraticTetrahedron{}); }

TEST(QuadraticTetrahedron, PointsIntegrateQuadratics) { expect_points_exact(QuadraticTetrahedron{}); }

TEST(QuadraticTetrahedron, FacesShareUniformFlux) { expect_faces_exact(QuadraticTetrahedron{}); }

TEST(LinearHexahedron, ValuesReproduceTrilinearField)
{
    const LinearHexahedron element;
    const auto field = [](const Vec3& p) {
        const double x = p.x();
        const double y = p.y();
        const double z = p.z();
        return 1 + 2 * x - 3 * y + 5 * z + x * y - 4 * y * z + 6 * x * z + 7 * x * y * z;
    };
    const Vec3 at(0.3, 0.6, 0.8);
    std::array<double, 8> value{};
    element.values(at, value);
    double sum = 0;
    for (int a = 0; a < 8; ++a)
        sum += value[a] * field(element.nodes()[a]);
    EXPECT_NEAR(sum, field(at), 1e-14);
}

TEST(LinearHexahedron, GradientsReproduceLinearField) { expect_gradients_exact(LinearHexahedron{}); }

TEST(LinearHexahedron, PointsIntegrateQuadraticsPerAxis)
{
    // A product of two gradients has degree 2 along each axis.
    const LinearHexahedron element;
    for (int i = 0; i <= 2; ++i)
    {
        for (int j = 0; j <= 2; ++j)
        {
            for (int k = 0; k <= 2; ++k)
            {
                double sum = 0;
                for (const auto& [at, weight] : element.points())
                    sum += weight * std::pow(at.x(), i) * std::pow(at.y(), j) * std::pow(at.z(), k);
                EXPECT_NEAR(sum, 1.0 / ((i + 1) * (j + 1) * (k + 1)), 1e-15);
            }
        }
    }
}

TEST(LinearHexahedron, FacesAreTheSidesOfTheCube)
{
    // The nodes of a face average to its middle, one middle per side.
    const LinearHexahedron element;
    const std::array<Vec3, 6> middle{Vec3(0, 0.5, 0.5), Vec3(1, 0.5, 0.5), Vec3(0.5, 0, 0.5),
                                     Vec3(0.5, 1, 0.5), Vec3(0.5, 0.5, 0), Vec3(0.5, 0.5, 1)};
    ASSERT_EQ(element.faces().size(), 6u);
    for (int f = 0; f < 6; ++f)
    {
        Vec3 at;
        for (const auto& [node, share] : element.faces()[f])
            at = at + element.nodes()[node] * share;
        EXPECT_LT((at - middle[f]).norm(), 1e-15) << f;
    }
}

TEST(LinearHexahedron, ContainsStopsAtEveryFace)
{
    const LinearHexahedron element;
    EXPECT_TRUE(element.contains({0.9, 0.9, 0.9})); // outside a tetrahedron
    for (int d = 0; d < 3; ++d)
    {
        for (const double at : {-0.01, 1.01})
        {
            Vec3 point(0.5, 0.5, 0.5);
            point[d] = at;
            EXPECT_FALSE(element.contains(point));
        }
    }
}

TEST(LinearHexahedron, IntegrateKeepsConstantStrainInASkewedCell)
{
    // Σ_a x_a ⊗ ∇N_a is the identity at every point, wherever the corners are.
    const LinearHexahedron element;
    std::vector<Vec3> position(element.nodes().begin(), element.nodes().end());
    position[6] = Vec3(1.2, 1.1, 1.3);
    position[1] = Vec3(1.1, -0.1, 0.05);
    ASSERT_TRUE(integrate(element, position, [&](std::span<const Vec3> gradient, double) {
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                double sum = 0;
                for (int n = 0; n < 8; ++n)
                    sum += position[n][i] * gradient[n][j];
                EXPECT_NEAR(sum, i == j, 1e-14);
            }
        }
    }));
}

TEST(QuadraticHexahedron, ValuesReproduceQuadraticField)
{
    expect_values_exact(QuadraticHexahedron{}, Vec3(0.3, 0.6, 0.8));
}

TEST(QuadraticHexahedron, GradientsReproduceQuadraticField) { expect_gradients_exact(QuadraticHexahedron{}); }

TEST(QuadraticHexahedron, PointsIntegrateQuarticsPerAxis)
{
    // A product of two gradients has degree 4 along each axis.
    const QuadraticHexahedron element;
    for (int i = 0; i <= 4; ++i)
    {
        for (int j = 0; j <= 4; ++j)
        {
            for (int k = 0; k <= 4; ++k)
            {
                double sum = 0;
                for (const auto& [at, weight] : element.points())
                    sum += weight * std::pow(at.x(), i) * std::pow(at.y(), j) * std::pow(at.z(), k);
                EXPECT_NEAR(sum, 1.0 / ((i + 1) * (j + 1) * (k + 1)), 1e-15);
            }
        }
    }
}

TEST(QuadraticHexahedron, FacesShareUniformFlux)
{
    // Σ share g(node) is the mean of g over the side, for quadratic g.
    const QuadraticHexahedron element;
    ASSERT_EQ(element.faces().size(), 6u);
    for (int f = 0; f < 6; ++f)
    {
        const int normal = f / 2;
        const int a = (normal + 1) % 3;
        const int b = (normal + 2) % 3;
        std::array<double, 6> mean{};
        for (const auto& [node, share] : element.faces()[f])
        {
            const Vec3& at = element.nodes()[node];
            EXPECT_EQ(at[normal], f % 2);
            mean[0] += share;
            mean[1] += share * at[a];
            mean[2] += share * at[b];
            mean[3] += share * at[a] * at[a];
            mean[4] += share * at[b] * at[b];
            mean[5] += share * at[a] * at[b];
        }
        const std::array<double, 6> exact{1, 0.5, 0.5, 1.0 / 3, 1.0 / 3, 0.25};
        for (int m = 0; m < 6; ++m)
            EXPECT_NEAR(mean[m], exact[m], 1e-15) << f << ' ' << m;
    }
}

TEST(Element, ConstructorRejectsMonomialsThatFitNoShapeFunctions)
{
    ElementTable table{.dimension = 1,
                       .order = 1,
                       .nodes = {{0, 0, 0}, {1, 0, 0}},
                       .monomials = {{0, 0, 0}, {0, 1, 0}},
                       .points = {{{0.5, 0, 0}, 1}},
                       .faces = {},
                       .sides = {{{1, 0, 0}, 0}, {{-1, 0, 0}, 1}}};
    EXPECT_THROW(Element{table}, std::invalid_argument); // y is zero on x
    table.monomials = {{0, 0, 0}};
    EXPECT_THROW(Element{table}, std::invalid_argument);
    table.monomials = {{0, 0, 0}, {1, 0, 0}};
    EXPECT_NO_THROW(Element{table});
    table.dimension = 2;
    EXPECT_THROW(Element{table}, std::invalid_argument);
}

TEST(Element, ConstructorRejectsAnElementWithoutBounds)
{
    // Without sides every point would lie inside.
    ElementTable table{.dimension = 1,
                       .order = 1,
                       .nodes = {{0, 0, 0}, {1, 0, 0}},
                       .monomials = {{0, 0, 0}, {1, 0, 0}},
                       .points = {{{0.5, 0, 0}, 1}},
                       .faces = {},
                       .sides = {}};
    EXPECT_THROW(Element{table}, std::invalid_argument);
}

TEST(LinearTetrahedron, ContainsWorksWhenBuiltAsAStatic)
{
    EXPECT_FALSE(kStaticTetrahedron.contains({2, 2, 2}));
    EXPECT_FALSE(kStaticQuadratic.contains({2, 2, 2}));
}

TEST(Element, IntegrateMapsGradientsAndVolume)
{
    // Edges a, b, c from the origin corner: volume = a · (b × c) / 6 = 4.
    const Vec3 origin(1, -2, 3);
    const Vec3 a(2, 0, 0);
    const Vec3 b(1, 3, 0);
    const Vec3 c(-1, 1, 4);
    const std::array<Vec3, 4> position{origin, origin + a, origin + b, origin + c};
    double total = 0;
    ASSERT_TRUE(integrate(LinearTetrahedron{}, position, [&](std::span<const Vec3> gradient, double volume) {
        total += volume;
        // Σ_a x_a ⊗ ∇N_a is the identity.
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                double sum = 0;
                for (int n = 0; n < 4; ++n)
                    sum += position[n][i] * gradient[n][j];
                EXPECT_NEAR(sum, i == j, 1e-14);
            }
        }
    }));
    EXPECT_NEAR(total, 4, 1e-14);
}

TEST(Element, IntegrateRejectsFlatAndInvertedElements)
{
    const auto accepted = [](const std::array<Vec3, 4>& position) {
        return integrate(LinearTetrahedron{}, position, [](std::span<const Vec3>, double) {});
    };
    EXPECT_FALSE(accepted({{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}}}));
    EXPECT_FALSE(accepted({{{0, 0, 0}, {0, 1, 0}, {1, 0, 0}, {0, 0, 1}}}));
}

TEST(Element, IntegrateMapsSegmentInSpace)
{
    // Length 3 along (1, 2, 2) / 3: the gradient of N1 is that direction / 3.
    const std::array<Vec3, 2> position{Vec3(1, 1, 1), Vec3(2, 3, 3)};
    double total = 0;
    ASSERT_TRUE(integrate(LinearSegment{}, position, [&](std::span<const Vec3> gradient, double length) {
        total += length;
        const Vec3 exact(1.0 / 9, 2.0 / 9, 2.0 / 9);
        EXPECT_LT((gradient[1] - exact).norm(), 1e-15);
        EXPECT_LT((gradient[0] + exact).norm(), 1e-15);
    }));
    EXPECT_NEAR(total, 3, 1e-14);
    const std::array<Vec3, 2> flat{Vec3(1, 1, 1), Vec3(1, 1, 1)};
    EXPECT_FALSE(integrate(LinearSegment{}, flat, [](std::span<const Vec3>, double) {}));
}

TEST(Element, LocateInvertsTheMap)
{
    // One edge middle is moved, so the map is not affine.
    const QuadraticTetrahedron element;
    std::vector<Vec3> position;
    for (const Vec3& node : element.nodes())
        position.emplace_back(1 + 2 * node.x() + node.y(), 3 * node.y(), 4 * node.z());
    position[4] = position[4] + Vec3(0.05, -0.1, 0.1);
    const Vec3 at(0.3, 0.2, 0.1);
    std::vector<double> value(10);
    element.values(at, value);
    Vec3 point;
    for (int a = 0; a < 10; ++a)
        point = point + position[a] * value[a];
    const auto found = locate(element, position, point);
    ASSERT_TRUE(found);
    EXPECT_LT((*found - at).norm(), 1e-12);
}

TEST(Element, LocateRejectsPointsOutside)
{
    const LinearTetrahedron element;
    const auto corners = element.nodes();
    EXPECT_TRUE(locate(LinearTetrahedron{}, corners, {0.5, 0.5, 0}));
    EXPECT_FALSE(locate(LinearTetrahedron{}, corners, {0.6, 0.6, 0}));
    const std::array<Vec3, 2> line{Vec3(0, 0, 0), Vec3(2, 0, 0)};
    EXPECT_TRUE(locate(LinearSegment{}, line, {2, 0, 0}));
    EXPECT_FALSE(locate(LinearSegment{}, line, {1, 0.1, 0}));
}

TEST(LinearTriangle, ValuesReproduceAffineField)
{
    const LinearTriangle element;
    EXPECT_EQ(element.dimension(), 2);
    EXPECT_EQ(element.order(), 1);
    expect_values_exact(element, {0.2, 0.3, 0});
    ASSERT_EQ(element.points().size(), 1u);
    EXPECT_EQ(element.points()[0].weight, 0.5);
    EXPECT_LT((element.points()[0].at - Vec3(1.0 / 3, 1.0 / 3, 0)).norm(), 1e-15);
}

TEST(LinearTriangle, FacesDivideEachEdgeEqually)
{
    const LinearTriangle element;
    ASSERT_EQ(element.faces().size(), 3u);
    for (int i = 0; i < 3; ++i)
    {
        const auto& face = element.faces()[i];
        ASSERT_EQ(face.size(), 2u);
        for (int j = 0; j < 2; ++j)
        {
            EXPECT_EQ(face[j].node, (i + j) % 3);
            EXPECT_EQ(face[j].share, 0.5);
        }
    }
}

TEST(LinearTriangle, IntegrateMapsGradientsOnInclinedSurface)
{
    // Edges (2,0,0) and (1,3,4) span area 5. The duals are tangent to the surface.
    const std::array<Vec3, 3> position{{{1, 2, 3}, {3, 2, 3}, {2, 5, 7}}};
    double total = 0;
    ASSERT_TRUE(integrate(LinearTriangle{}, position, [&](std::span<const Vec3> g, double area) {
        total += area;
        EXPECT_LT((g[1] - Vec3(0.5, -0.06, -0.08)).norm(), 1e-15);
        EXPECT_LT((g[2] - Vec3(0, 0.12, 0.16)).norm(), 1e-15);
        EXPECT_LT((g[0] + g[1] + g[2]).norm(), 1e-15);
    }));
    EXPECT_NEAR(total, 5, 1e-14);
}

TEST(LinearTriangle, IntegrateRejectsUnusableSurface)
{
    std::array<Vec3, 3> position{{{0, 0, 0}, {1, 1, 1}, {2, 2, 2}}};
    for (double z : {2.0, std::numeric_limits<double>::infinity()})
    {
        position[2].z() = z;
        EXPECT_FALSE(integrate(LinearTriangle{}, position, [](std::span<const Vec3>, double) { FAIL(); }));
    }
}

TEST(LinearTriangle, LocateRejectsOffSurfaceAndExteriorPoints)
{
    const LinearTriangle element;
    for (double size : {1e-6, 1.0, 1e6})
    {
        const std::array<Vec3, 3> position{{{0, 0, 0}, {size, 0, 0}, {0, size, size}}};
        const Vec3 point(size / 4, size / 2, size / 2);
        const auto at = locate(element, position, point);
        ASSERT_TRUE(at);
        EXPECT_LT((*at - Vec3(0.25, 0.5, 0)).norm(), 1e-14);
        EXPECT_FALSE(locate(element, position, point + Vec3(0, 1, -1) * (size * 1e-6)));
        EXPECT_FALSE(locate(element, position, point * 2));
    }
}
