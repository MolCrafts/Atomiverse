/// @file tests/cpu/finite_element/test_thin_shell.cpp
/// @brief Element work and nodal equilibrium from plane stress and Kirchhoff plate theory.
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "atomiverse/cpu/finite_element/thin_shell.h"

using ATV::Vec3;
using ATV::cpu::fem::ThinShell;

namespace
{
using Matrix = std::array<double, 225>;
using Field = std::array<double, 15>;
const std::array<Vec3, 3> kGradient{{{-1, -1, 0}, {1, 0, 0}, {0, 1, 0}}};

Field action(const Matrix& matrix, const Field& q)
{
    Field f{};
    for (std::ptrdiff_t row = 0; row < 15; ++row)
        f[row] = std::inner_product(q.begin(), q.end(), matrix.begin() + 15 * row, 0.0);
    return f;
}
} // namespace

TEST(ThinShell, ConstructorRejectsInvalidParameters)
{
    const double infinity = std::numeric_limits<double>::infinity();
    for (double bad : {0.0, -1.0, infinity, std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(ThinShell(bad, 0.25, 1), std::invalid_argument);
        EXPECT_THROW(ThinShell(1, 0.25, bad), std::invalid_argument);
    }
    for (double bad : {-1.0, 0.5, infinity, std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(ThinShell(1, bad, 1), std::invalid_argument);
}

TEST(ThinShell, AddRejectsIncompatibleGeometry)
{
    const ThinShell shell(1, 0.25, 0.1);
    Matrix k{};
    EXPECT_THROW(shell.add({}, 1, k), std::invalid_argument);
    EXPECT_THROW(shell.add(kGradient, 0, k), std::invalid_argument);
    EXPECT_THROW(shell.add(kGradient, 1, {}), std::invalid_argument);
    auto g = kGradient;
    g[1].z() = 1;
    EXPECT_THROW(shell.add(g, 1, k), std::invalid_argument);
    g[1] = g[2];
    EXPECT_THROW(shell.add(g, 1, k), std::invalid_argument);
}

TEST(ThinShell, AddAccumulatesSymmetricUncoupledBlocks)
{
    const ThinShell shell(11250, 0.25, 0.02);
    Matrix k{};
    Matrix thick{};
    shell.add(kGradient, 0.5, k);
    ThinShell(11250, 0.25, 0.04).add(kGradient, 0.5, thick);
    auto twice = k;
    shell.add(kGradient, 0.5, twice);
    for (int i = 0; i < 15; ++i)
    {
        for (int j = 0; j < 15; ++j)
        {
            const int at = 15 * i + j;
            EXPECT_EQ(k[at], k[15 * j + i]);
            EXPECT_NEAR(twice[at], 2 * k[at], 1e-14);
            if ((i % 5 < 2) != (j % 5 < 2))
            {
                EXPECT_EQ(k[at], 0);
            }
            EXPECT_NEAR(thick[at], (i % 5 < 2 ? 2 : 8) * k[at], 1e-14);
        }
    }
}

TEST(ThinShell, AddAnnihilatesSixRigidMotions)
{
    Matrix k{};
    ThinShell(11250, 0.25, 0.02).add(kGradient, 0.5, k);
    // u = a + omega cross x, slopes = (-omega_y, omega_x).
    std::array<Field, 6> modes{};
    for (int i = 0; i < 3; ++i)
    {
        for (int d = 0; d < 3; ++d)
            modes[d][5 * i + d] = 1;
        modes[3][5 * i + 4] = 1;
        modes[4][5 * i + 3] = -1;
    }
    modes[3][12] = 1;
    modes[4][7] = -1;
    modes[5][6] = 1;
    modes[5][10] = -1;
    for (const auto& q : modes)
    {
        for (double f : action(k, q))
            EXPECT_NEAR(f, 0, 1e-13);
    }
}

TEST(ThinShell, AddPreservesTransverseTranslationExactly)
{
    // Constant w has zero curvature. Every transverse force is the sum
    // of the three corresponding stiffness entries, also on a fine mesh.
    Matrix k{};
    const std::array<Vec3, 3> gradient{{{-32, 0, 0}, {32, -32, 0}, {0, 32, 0}}};
    ThinShell(11250, 0.25, 0.02).add(gradient, 1.0 / 2048, k);
    for (int row : {2, 7, 12})
        EXPECT_EQ(k[15 * row + 2] + k[15 * row + 7] + k[15 * row + 12], 0);
}

TEST(ThinShell, AddBalancesUniformResultantsOnSquare)
{
    // Two triangles along the diagonal (1,0) to (0,1). With eps_xx = kappa_xx = 1,
    // eps_yy = -nu, the boundary resultants are Nxx = Eh, Mxx = D, Myy = nu D.
    // Each end takes half its edge load. Verify every row, including reactions.
    Matrix k{};
    ThinShell(11250, 0.25, 0.02).add(kGradient, 0.5, k);
    const Field first{0, 0, 0, 0, 0, 1, 0, 0.5, 1, 0, 0, -0.25, 0, 0, 0};
    const Field second{1, -0.25, 0.5, 1, 0, 0, -0.25, 0, 0, 0, 1, 0, 0.5, 1, 0};
    auto g = kGradient;
    for (auto& v : g)
        v = v * (-1);
    Matrix other{};
    ThinShell(11250, 0.25, 0.02).add(g, 0.5, other);
    const auto a = action(k, first);
    const auto b = action(other, second);
    for (int node = 0; node < 4; ++node)
    {
        const double nx = node % 2 ? 1 : -1;
        const double ny = node / 2 ? 1 : -1;
        const std::array<double, 5> load{112.5 * nx, 0, 0, 0.004 * nx, 0.001 * ny};
        for (int d = 0; d < 5; ++d)
        {
            const double force = (node < 3 ? a[node * 5 + d] : 0) + (node > 0 ? b[(3 - node) * 5 + d] : 0);
            EXPECT_NEAR(force, load[d], 1e-13);
        }
    }
}

TEST(ThinShell, AddIntegratesShearAndTwistWork)
{
    // Unit engineering shear ux = y and pure twist w = xy (engineering curvature 2).
    // q' K q = area * (G h + 4 G h^3 / 12) with G = 4500.
    Matrix k{};
    ThinShell(11250, 0.25, 0.02).add(kGradient, 0.5, k);
    const Field q{0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0};
    const auto f = action(k, q);
    EXPECT_NEAR(std::inner_product(q.begin(), q.end(), f.begin(), 0.0), 45.006, 1e-13);
}

TEST(ThinShell, AddIntegratesVaryingCurvature)
{
    // Unit w1 only: the Kirchhoff edge conditions give curvature
    // (6-12x-3y, -3x, -3x-3y). Integrating x^i y^j as i!j!/(i+j+2)!
    // gives D (45-3 nu)/8 = 177/4000 on this right triangle.
    Matrix k{};
    ThinShell(11250, 0.25, 0.02).add(kGradient, 0.5, k);
    EXPECT_NEAR(k[7 * 15 + 7], 177.0 / 4000, 1e-15);
}
