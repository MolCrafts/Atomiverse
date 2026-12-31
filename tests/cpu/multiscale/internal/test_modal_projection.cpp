/// @file tests/cpu/multiscale/internal/test_modal_projection.cpp
#include "atomiverse/cpu/multiscale/internal/modal_projection.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

using ATV::Vec3;
using ATV::cpu::multiscale::internal::ModalProjection;

namespace
{
using Field = std::vector<Vec3>;
constexpr auto linear = [] {
    std::array<double, 16> alpha{};
    for (int i = 0; i < 16; ++i)
        alpha[i] = (31 - 2 * i) / 32.;
    return alpha;
}();
} // namespace

TEST(ModalProjection, ConstructorChecksAllTransverseModesTogether)
{
    // For four fine sites, the two one-axis eigenvalues of PᵀP are 2 and 1.
    // For this profile, the s=1 block has a smallest singular value <= 1.69e-5
    // and the s=4 block a physical largest >= 2.15. Each block alone passes.
    auto alpha = linear;
    for (int i = 0; i < 16; ++i)
        alpha[i] = .5 - 1.1e-5 * i;
    EXPECT_THROW(ModalProjection(alpha, 4, 4), std::invalid_argument);

    // The last atomic plane is light. A larger section has the same spectral
    // extremes but its pointwise absolute mode sums exceed the gain limit.
    for (int i = 0; i < 15; ++i)
        alpha[i] = 1 - .02 * (i + 1);
    alpha.back() = 2e-5;
    EXPECT_NO_THROW(ModalProjection(alpha, 4, 4));
    EXPECT_THROW(ModalProjection(alpha, 24, 24), std::invalid_argument);
}

TEST(ModalProjection, ConstructorRejectsInvalidPeriodicGeometryAndProfile)
{
    for (int n : {std::numeric_limits<int>::min(), 0, 2, 5, 26, std::numeric_limits<int>::max()})
    {
        EXPECT_THROW(ModalProjection(linear, n, 4), std::invalid_argument);
        EXPECT_THROW(ModalProjection(linear, 4, n), std::invalid_argument);
    }
    EXPECT_THROW(ModalProjection({}, 4, 4), std::invalid_argument);
    auto alpha = linear;
    alpha[5] = alpha[4];
    EXPECT_THROW(ModalProjection(alpha, 4, 4), std::invalid_argument);
}

TEST(ModalProjection, ProjectRemovesMassScaledConstraintTransposeAtPeriodicCorner)
{
    // C = [HᵀD, −HᵀDH]. Projecting M⁻¹ Cᵀ e must give zero with
    // impulse −Cᵀ e. Select the node at (8,0,0), where D = 1/16.
    ModalProjection projection(linear, 4, 6);
    const Vec3 e{1., -2., 3.};
    Field atoms(std::size_t{17} * 24);
    Field nodes(std::size_t{9} * 6);
    Field pa(atoms.size());
    Field pn(nodes.size());
    Field expected_a(atoms.size());
    Field expected_n(nodes.size());
    const auto hat = [](int r) { return std::max(0., 1. - .5 * r); };
    for (int x = 7; x <= 9; ++x)
    {
        for (int y = 0; y < 4; ++y)
        {
            for (int z = 0; z < 6; ++z)
            {
                const int a = (4 * x + y) * 6 + z;
                const double h = hat(std::abs(x - 8)) * hat(std::min(y, 4 - y)) * hat(std::min(z, 6 - z));
                expected_a[a] = e * (-h / 16);
                atoms[a] = e * (h / (16 - x));
            }
        }
    }
    // Products of one-dimensional hats sum to 3/2 on the diagonal,
    // 1/4 for a neighbour. Both y neighbours coincide, giving 1/2.
    for (int i = 3; i <= 5; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            for (int k = 0; k < 3; ++k)
            {
                const int n = (i * 2 + j) * 3 + k;
                const double gram = (i == 4 ? 1.5 : .25) * (j == 0 ? 1.5 : .5) * (k == 0 ? 1.5 : .25);
                expected_n[n] = e * (gram / 16);
                nodes[n] = e * (-gram / (16 * i));
            }
        }
    }
    projection.project(atoms, nodes, pa, pn);
    for (std::size_t a = 0; a < atoms.size(); ++a)
    {
        EXPECT_LT(atoms[a].norm(), 1e-12);
        EXPECT_LT((pa[a] - expected_a[a]).norm(), 1e-12);
    }
    for (std::size_t n = 0; n < nodes.size(); ++n)
    {
        EXPECT_LT(nodes[n].norm(), 1e-12);
        EXPECT_LT((pn[n] - expected_n[n]).norm(), 1e-12);
    }
}

TEST(ModalProjection, ProjectPreservesAffineFieldAndUnresolvedAtomicMotion)
{
    ModalProjection projection(linear, 6, 8);
    Field atoms(std::size_t{17} * 48);
    Field nodes(std::size_t{9} * 12);
    Field pa(atoms.size());
    Field pn(nodes.size());
    // A linear axial field is compatible. The additional (-1)^y term
    // vanishes under the transverse [1/2, 1, 1/2] restriction.
    for (int i = 0; i < 17 * 48; ++i)
    {
        const int layer = i / 48;
        atoms[i] = {1., static_cast<double>(layer), i / 8 % 2 ? -1. : 1.};
    }
    for (int i = 0; i < 9 * 12; ++i)
    {
        const int layer = i / 12;
        nodes[i] = {1., 2. * layer, 0.};
    }
    const auto a = atoms;
    const auto n = nodes;
    projection.project(atoms, nodes, pa, pn);
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        EXPECT_LT((atoms[i] - a[i]).norm(), 1e-12);
        EXPECT_LT(pa[i].norm(), 1e-12);
    }
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        EXPECT_LT((nodes[i] - n[i]).norm(), 1e-12);
        EXPECT_LT(pn[i].norm(), 1e-12);
    }
}

TEST(ModalProjection, ResidualCountsCoincidentNeighboursAtBothSeams)
{
    const ModalProjection projection(linear, 4, 4);
    Field atoms(272);
    Field nodes(36);
    Field result(36);
    nodes[std::size_t{4} * 4] = Vec3::unit_z();
    projection.residual(atoms, nodes, result);
    // A single coarse basis function on the middle plane gives
    // -Hᵀ D H e, with D constant across the support of the hat.
    for (int i = 0; i < 9; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            for (int k = 0; k < 2; ++k)
            {
                const double x = i == 4 ? 1.5 : std::abs(i - 4) == 1 ? .25 : 0.;
                EXPECT_EQ(result[(i * 2 + j) * 2 + k].z(), -x * (j ? .5 : 1.5) * (k ? .5 : 1.5) / 16);
            }
        }
    }
}

TEST(ModalProjection, ProjectRejectsBadInputBeforeChangingEitherSide)
{
    ModalProjection projection(linear, 4, 4);
    Field atoms(272, Vec3::unit_x());
    Field nodes(36);
    Field pa(272, Vec3::unit_y());
    Field pn(36, Vec3::unit_z());
    EXPECT_THROW(projection.project({}, nodes, pa, pn), std::invalid_argument);
    EXPECT_THROW(projection.project(atoms, nodes, pa, {}), std::invalid_argument);
    nodes.back().x() = std::numeric_limits<double>::infinity();
    EXPECT_THROW(projection.project(atoms, nodes, pa, pn), std::invalid_argument);
    nodes.back() = Vec3::zeros();
    const auto high = std::numeric_limits<double>::max();
    std::ranges::fill(atoms, Vec3::unit_x() * high);
    EXPECT_THROW(projection.project(atoms, nodes, pa, pn), std::overflow_error);
    EXPECT_EQ(atoms.front().x(), high);
    EXPECT_EQ(nodes.front().x(), 0.);
    EXPECT_EQ(pa.front().y(), 1.);
    EXPECT_EQ(pn.front().z(), 1.);
    std::ranges::fill(atoms, Vec3::zeros());
    projection.project(atoms, nodes, pa, pn);
    EXPECT_EQ(pa.front().norm_squared(), 0.);
    EXPECT_EQ(pn.front().norm_squared(), 0.);
}

TEST(ModalProjection, ResidualRejectsOverflowBeforePublishingAndCanRetry)
{
    const ModalProjection projection(linear, 4, 4);
    Field atoms(272);
    Field nodes(36);
    Field result(36, Vec3::unit_y());
    EXPECT_THROW(projection.residual(atoms, nodes, {}), std::invalid_argument);
    nodes.back().z() = std::numeric_limits<double>::max();
    EXPECT_THROW(projection.residual(atoms, nodes, result), std::overflow_error);
    for (const auto& value : result)
        EXPECT_EQ(value.y(), 1.);
    nodes.back() = Vec3::zeros();
    projection.residual(atoms, nodes, result);
    for (const auto& value : result)
        EXPECT_EQ(value.norm_squared(), 0.);
}
