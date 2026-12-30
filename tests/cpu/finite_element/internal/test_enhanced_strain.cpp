/// @file tests/cpu/finite_element/internal/test_enhanced_strain.cpp
/// @brief Condensed brick stiffness against rigid motion and exact elastic fields.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/finite_element/internal/enhanced_strain.h"

namespace
{
using ATV::Vec3;
using namespace ATV::cpu::fem;
using Cell = std::array<Vec3, 8>;
using Matrix = std::array<double, std::size_t{24} * 24>;

Vec3 rotate(const Vec3& v)
{
    return Vec3{v.x() + 2 * v.y() + 2 * v.z(), 2 * v.x() + v.y() - 2 * v.z(), -2 * v.x() + 2 * v.y() - v.z()} / 3;
}

void check_load(const Matrix& k, const Cell& u, const Cell& force, double energy)
{
    double twice = 0;
    for (int i = 0; i < 24; ++i)
    {
        double load = 0;
        for (int j = 0; j < 24; ++j)
            load += k[i * 24 + j] * u[j / 3][j % 3];
        const double expected = force[i / 3][i % 3];
        EXPECT_NEAR(load, expected, expected == 0 ? 1e-8 : 1e-8 * std::abs(expected));
        twice += load * u[i / 3][i % 3];
    }
    EXPECT_NEAR(twice / 2, energy, 1e-8 * energy);
}

TEST(EnhancedStrain, EnhancedStiffnessHasOnlySixRigidModes)
{
    const LinearHexahedron element(HexahedronStrain::Enhanced);
    Cell rotated;
    Cell beam;
    for (int a = 0; a < 8; ++a)
    {
        const auto q = element.nodes()[a];
        rotated[a] = rotate(q);
        beam[a] = {2 * q.x(), 0.1 * q.y(), 0.1 * q.z()};
    }
    Cell warped = rotated;
    warped[6] = rotate({1.1, 0.9, 1.2});
    for (const auto& position : {rotated, warped, beam})
    {
        auto k = xt::xtensor<double, 2>::from_shape({24, 24});
        ASSERT_TRUE(internal::enhanced_stiffness(element, Elasticity(1e7, 0.25), position, {k.data(), k.size()}, 0));
        for (int i = 0; i < 24; ++i)
        {
            for (int j = 0; j < i; ++j)
                ASSERT_EQ(k(i, j), k(j, i));
        }
        const auto eigenvalues = std::get<0>(xt::linalg::eigh(k));
        const double threshold = 1e-10 * eigenvalues(23);
        ASSERT_GT(threshold, 0);
        for (int i = 0; i < 6; ++i)
            EXPECT_LE(std::abs(eigenvalues(i)), threshold);
        EXPECT_GT(eigenvalues(6), threshold);
        for (int d = 0; d < 3; ++d)
        {
            Vec3 axis;
            axis[d] = 1;
            for (int i = 0; i < 24; ++i)
            {
                double translation = 0;
                double rotation = 0;
                for (int a = 0; a < 8; ++a)
                {
                    translation += k(i, 3 * a + d);
                    const auto motion = axis.cross(position[a]);
                    for (int j = 0; j < 3; ++j)
                        rotation += k(i, 3 * a + j) * motion[j];
                }
                EXPECT_NEAR(translation, 0, threshold);
                EXPECT_NEAR(rotation, 0, threshold);
            }
        }
    }
}

TEST(EnhancedStrain, EnhancedStiffnessMatchesRotatedFaceTractions)
{
    // u = R A q. Hooke's law gives sigma = 1000 * [[52,4,4],[4,60,4],[4,4,68]] Pa.
    // Each corner carries a quarter of the resultant on each adjoining face.
    const LinearHexahedron element(HexahedronStrain::Enhanced);
    Cell position;
    Cell u;
    Cell force;
    for (int a = 0; a < 8; ++a)
    {
        const auto q = element.nodes()[a];
        position[a] = rotate(q);
        u[a] = rotate({2 * q.x() + q.y(), 3 * q.y() + q.z(), q.x() + 4 * q.z()}) * 0.001;
        const auto n = q * 2 - Vec3{1, 1, 1};
        const double shear = 4 * (n.x() + n.y() + n.z());
        force[a] = rotate({48 * n.x() + shear, 56 * n.y() + shear, 64 * n.z() + shear}) * 250;
    }
    Matrix k;
    ASSERT_TRUE(internal::enhanced_stiffness(element, Elasticity(1e7, 0.25), position, k, 0));
    check_load(k, u, force, 284);
}

TEST(EnhancedStrain, EnhancedStiffnessMatchesPureBending)
{
    // M = 100 N m, I = 1/120000 m^4, curvature = M/(EI) = 0.001/m.
    // Integrating -M z/I on the end gives +/- M/(2h) at its four corners.
    const LinearHexahedron element(HexahedronStrain::Enhanced);
    Cell position;
    Cell u;
    Cell force;
    for (int a = 0; a < 8; ++a)
    {
        const auto q = element.nodes()[a];
        const double x = 2 * q.x();
        const double z = 0.1 * (q.z() - 0.5);
        position[a] = {x, 0.1 * q.y(), z};
        u[a] = {-0.001 * x * z, 0, 0.0005 * x * x};
        force[a] = {(1 - x) * (2 * q.z() - 1) * 500, 0, 0};
    }
    Matrix k;
    ASSERT_TRUE(internal::enhanced_stiffness(element, Elasticity(12e9, 0), position, k, 0));
    check_load(k, u, force, 0.1);
}

TEST(EnhancedStrain, EnhancedStiffnessRejectsInvalidMaps)
{
    const LinearHexahedron element(HexahedronStrain::Enhanced);
    const Elasticity material(1, 0);
    Matrix k;
    for (double height : {0., -1.})
    {
        Cell position;
        for (int a = 0; a < 8; ++a)
        {
            position[a] = element.nodes()[a];
            position[a][2] *= height;
        }
        EXPECT_FALSE(internal::enhanced_stiffness(element, material, position, k, 0));
    }
    Cell folded;
    std::ranges::copy(element.nodes(), folded.begin());
    folded[6][2] = -1; // positive center determinant, negative near this corner
    EXPECT_FALSE(internal::enhanced_stiffness(element, material, folded, k, 0));
}
} // namespace
