/// @file tests/cpu/longrange/test_fmm_tree.cpp
/// @brief Unit tests of the adaptive-octree `FmmTree`
///        (cpu/longrange/fmm_tree.h) against the direct O(N²) sum.

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/longrange/fmm_tree.h"

using namespace ATV;
using ATV::longrange::FmmTree;

namespace
{

AccReal direct_energy(const std::vector<Vec3>& pos, const std::vector<AccReal>& q)
{
    AccReal e = 0.0;
    const std::size_t N = pos.size();
    for (std::size_t i = 0; i < N; ++i)
    {
        for (std::size_t j = i + 1; j < N; ++j)
        {
            const AccReal r = (pos[i] - pos[j]).norm();
            if (r > 0.0)
                e += q[i] * q[j] / r;
        }
    }
    return e;
}

void direct_potentials(const std::vector<Vec3>& pos, const std::vector<AccReal>& q, std::vector<AccReal>& phi)
{
    const std::size_t N = pos.size();
    phi.assign(N, 0.0);
    for (std::size_t i = 0; i < N; ++i)
    {
        for (std::size_t j = 0; j < N; ++j)
        {
            if (i == j)
                continue;
            const AccReal r = (pos[i] - pos[j]).norm();
            if (r > 0.0)
                phi[i] += q[j] / r;
        }
    }
}

constexpr int kRandomOrder = 8; ///< expansion order of the random-cloud tests
constexpr int kRandomLeaf = 8;  ///< leaf capacity of the random-cloud tests

/// 128 charges in [-1, 1] at positions in the cube [-1, 1]^3, seed 42.
void random_charges(std::vector<Vec3>& pos, std::vector<AccReal>& q)
{
    const int N = 128;
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    pos.assign(static_cast<std::size_t>(N), Vec3::zeros());
    q.assign(static_cast<std::size_t>(N), 0.0);
    for (int i = 0; i < N; ++i)
    {
        pos[static_cast<std::size_t>(i)] = Vec3{U(rng), U(rng), U(rng)};
        q[static_cast<std::size_t>(i)] = U(rng);
    }
}

} // namespace

TEST(FmmTree, ConstructorRejectsNonPositiveArguments)
{
    EXPECT_THROW(FmmTree(0, 4), std::invalid_argument);
    EXPECT_THROW(FmmTree(-1, 4), std::invalid_argument);
    EXPECT_THROW(FmmTree(4, 0), std::invalid_argument);
    EXPECT_THROW(FmmTree(4, -2), std::invalid_argument);
}

TEST(FmmTree, EnergyOfSingleParticleIsZero)
{
    FmmTree tree(4, 4);
    std::vector<Vec3> pos = {Vec3{1, 2, 3}};
    std::vector<AccReal> q = {1.0};
    EXPECT_NEAR(tree.energy(pos, q), 0.0, 1e-15);
}

TEST(FmmTree, PotentialsOfSingleParticleIsZero)
{
    FmmTree tree(4, 4);
    std::vector<Vec3> pos = {Vec3{1, 2, 3}};
    std::vector<AccReal> q = {1.0};
    std::vector<AccReal> phi;
    tree.potentials(pos, q, phi);
    ASSERT_EQ(phi.size(), 1u);
    EXPECT_NEAR(phi[0], 0.0, 1e-15);
}

TEST(FmmTree, EnergyOfTwoNearParticlesMatchesDirectSum)
{
    // Two particles always fall into near field of a coarse tree.
    FmmTree tree(6, 8);
    std::vector<Vec3> pos = {Vec3{0, 0, 0}, Vec3{1, 0, 0}};
    std::vector<AccReal> q = {1.0, -1.0};
    const AccReal e_ref = direct_energy(pos, q);
    EXPECT_NEAR(tree.energy(pos, q), e_ref, 1e-12);
}

TEST(FmmTree, EnergyWithUnsplitRootMatchesDirectSum)
{
    // max_per_leaf large enough that root never splits → pure direct sum.
    FmmTree tree(4, 100);
    std::vector<Vec3> pos;
    std::vector<AccReal> q;
    for (int i = 0; i < 10; ++i)
    {
        pos.emplace_back(0.1 * i, 0.05 * i, -0.02 * i);
        q.push_back((i % 2 == 0) ? 1.0 : -1.0);
    }
    EXPECT_NEAR(tree.energy(pos, q), direct_energy(pos, q), 1e-12);
    EXPECT_TRUE(tree.node_is_leaf(0));
}

TEST(FmmTree, EnergyOfRandomChargesMatchesDirectSum)
{
    std::vector<Vec3> pos;
    std::vector<AccReal> q;
    random_charges(pos, q);

    FmmTree tree(kRandomOrder, kRandomLeaf);
    const AccReal e_fmm = tree.energy(pos, q);
    const AccReal e_ref = direct_energy(pos, q);
    const AccReal rel = std::abs(e_fmm - e_ref) / std::max(std::abs(e_ref), 1e-30);
    EXPECT_LT(rel, 1e-6) << "e_fmm=" << e_fmm << " e_ref=" << e_ref;
}

TEST(FmmTree, PotentialsOfRandomChargesMatchDirectSum)
{
    std::vector<Vec3> pos;
    std::vector<AccReal> q;
    random_charges(pos, q);
    const int N = static_cast<int>(pos.size());

    FmmTree tree(kRandomOrder, kRandomLeaf);
    std::vector<AccReal> phi_fmm;
    std::vector<AccReal> phi_ref;
    tree.potentials(pos, q, phi_fmm);
    direct_potentials(pos, q, phi_ref);
    AccReal max_abs = 0.0;
    AccReal max_rel = 0.0;
    for (int i = 0; i < N; ++i)
    {
        const AccReal dphi = std::abs(phi_fmm[static_cast<std::size_t>(i)] - phi_ref[static_cast<std::size_t>(i)]);
        max_abs = std::max(max_abs, dphi);
        const AccReal denom = std::max(std::abs(phi_ref[static_cast<std::size_t>(i)]), 1e-8);
        max_rel = std::max(max_rel, dphi / denom);
    }
    // Energy is the tight pin; per-particle φ can be slightly looser for
    // near-cancellations. Absolute 1e-5 covers the MAC truncation.
    EXPECT_LT(max_abs, 1e-5) << "max_rel=" << max_rel;
}

TEST(FmmTree, InteractionListPairsAreWellSeparated)
{
    const int N = 64;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    std::vector<Vec3> pos(static_cast<std::size_t>(N));
    std::vector<AccReal> q(static_cast<std::size_t>(N), 1.0);
    for (int i = 0; i < N; ++i)
        pos[static_cast<std::size_t>(i)] = Vec3{U(rng), U(rng), U(rng)};

    FmmTree tree(6, 4);
    (void)tree.energy(pos, q);

    for (const auto& pair : tree.interaction_list())
    {
        const int a = pair.first;
        const int b = pair.second;
        EXPECT_NE(a, b);
        // MAC: |cA−cB| / (rA+rB) ≥ 2 with r = half·√3.
        const Vec3 ca = tree.node_center(a);
        const Vec3 cb = tree.node_center(b);
        const AccReal ha = tree.node_half_width(a);
        const AccReal hb = tree.node_half_width(b);
        const AccReal ra = ha * std::numbers::sqrt3;
        const AccReal rb = hb * std::numbers::sqrt3;
        const AccReal dist = (ca - cb).norm();
        const AccReal c_ratio = dist / (ra + rb);
        EXPECT_GE(c_ratio, 2.0 * (1.0 - 1e-12)) << "pair (" << a << "," << b << ") c=" << c_ratio;
    }
}

TEST(FmmTree, EnergyBuildsLeavesWithinCapacity)
{
    const int N = 50;
    const int leaf = 3;
    std::vector<Vec3> pos(static_cast<std::size_t>(N));
    std::vector<AccReal> q(static_cast<std::size_t>(N), 1.0);
    for (int i = 0; i < N; ++i)
    {
        const int layer = i / 25;
        pos[static_cast<std::size_t>(i)] = Vec3{0.1 * (i % 5), 0.1 * ((i / 5) % 5), 0.1 * layer};
    }

    FmmTree tree(4, leaf);
    (void)tree.energy(pos, q);
    for (int i = 0; i < tree.num_nodes(); ++i)
    {
        if (tree.node_is_leaf(i))
        {
            EXPECT_LE(tree.node_particle_count(i), leaf);
        }
    }
}

TEST(FmmTree, PotentialsOfCoincidentPopulationUseOneDirectLeaf)
{
    FmmTree tree(4, 2);
    std::vector<Vec3> pos(10, Vec3{1, 2, 3});
    std::vector<AccReal> q(10, 1.0);
    std::vector<AccReal> phi;
    tree.potentials(pos, q, phi);
    EXPECT_EQ(tree.num_nodes(), 1);
    EXPECT_EQ(tree.node_particle_count(0), 10);
    // Preserve the existing direct-kernel convention of excluding zero distance.
    EXPECT_EQ(phi, std::vector<AccReal>(10, 0.0));
}

TEST(FmmTree, EnergyOfCoincidentClusterIncludesOtherParticles)
{
    FmmTree tree(6, 2);
    std::vector<Vec3> pos(8, Vec3{0, 0, 0});
    pos.emplace_back(2, 0, 0);
    std::vector<AccReal> q(pos.size(), 1.0);
    EXPECT_NEAR(tree.energy(pos, q), direct_energy(pos, q), 1e-12);
}

TEST(FmmTree, EnergyTerminatesWhenChildCentresRoundTogether)
{
    FmmTree tree(4, 1);
    const double x = 1e16;
    std::vector<Vec3> pos = {{x, x, x}, {std::nextafter(x, INFINITY), x, x}};
    std::vector<AccReal> q = {1, -1};
    EXPECT_NEAR(tree.energy(pos, q), direct_energy(pos, q), 1e-12);
    EXPECT_TRUE(tree.node_is_leaf(0));
}
