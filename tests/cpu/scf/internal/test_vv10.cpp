/// @file tests/cpu/scf/internal/test_vv10.cpp
/// @brief Unit tests of `cpu::scf::internal::VV10` (cpu/scf/internal/vv10.h).

#include "atomiverse/cpu/scf/internal/vv10.h"

#include <cmath>
#include <numbers>

#include <gtest/gtest.h>

namespace ATV::cpu::scf::internal
{
namespace
{

// PySCF 2.15.1, dft.numint._vv10nlc(rho, coords, rho, weights, coords, (6.0, 0.01)) with one
// function, P = 1: values (1, 0.7), x derivatives (0.1, 0.3), y and z derivatives zero, points
// (0, 0, 0) and (1, 2, -1) [Bohr], weights (0.8, 1.3).
//   energy    = exc . (weights rho[0])
//   potential = weights . (rho[0] vxc[0] + 2 rho[1]^2 vxc[1]) = dE/dP
constexpr double reference_energy = 0.0068347180469902034;
constexpr double reference_potential = 0.0067787221754854205;

TEST(VV10, AddMatchesReferenceOperatorForBothSpinPartitions)
{
    for (int copies : {1, 65})
    {
        MolecularGrid grid;
        grid.points = {{0, 0, 0, .8, 0}, {1, 2, -1, 1.3, 0}};
        XCGridBasis basis;
        auto& first = basis.blocks.emplace_back();
        first.ng = 2;
        first.ao = {0};
        first.phi = {{1.}, {.7}};
        first.dx = {{.1}, {.3}};
        first.dy = first.dz = {{0.}, {0.}};
        // Coincident copies that share the weight keep the integral, and their
        // number reaches the pairs of different tiles and a partial tile.
        for (auto& point : grid.points)
            point.weight /= copies;
        const auto pair = grid.points;
        const auto block = first;
        basis.blocks.resize(copies, block);
        for (int i = 1; i < copies; ++i)
        {
            grid.points.insert(grid.points.end(), pair.begin(), pair.end());
            basis.blocks[i].g0 = 2 * i;
        }
        VV10 term;
        term.prepare(grid.points.size(), 1);
        for (double a : {.5, .8})
        {
            const RealMatrix alpha = {{a}};
            const RealMatrix beta = {{1 - a}};
            RealMatrix potential = {{0.}};
            EXPECT_NEAR(term.add(basis, grid, alpha, beta, potential), reference_energy, 1e-15);
            EXPECT_NEAR(potential(0, 0), reference_potential, 1e-15);
        }
    }
}

TEST(VV10, AddIncludesThresholdSelfPairWithZeroGradient)
{
    MolecularGrid grid;
    grid.points = {{0, 0, 0, 1., 0}};
    XCGridBasis basis;
    auto& block = basis.blocks.emplace_back();
    block.ng = 1;
    block.ao = {0};
    block.phi = {{1.}};
    block.dx = block.dy = block.dz = {{0.}};
    VV10 term;
    term.prepare(1, 1);
    constexpr double pi = std::numbers::pi;
    constexpr double n = 1e-8;
    const double kappa = 9 * pi * std::pow(n / (9 * pi), 1. / 6);
    const double shift = std::pow(1. / 12, .75) / 32;
    // E = beta*n - 3*n^2/(8*kappa^3), with kappa proportional to n^(1/6).
    const double pair = 3 * n / (8 * kappa * kappa * kappa);
    RealMatrix alpha = {{n}};
    const RealMatrix beta = {{0.}};
    RealMatrix potential = {{0.}};
    EXPECT_NEAR(term.add(basis, grid, alpha, beta, potential), n * (shift - pair), 1e-23);
    EXPECT_NEAR(potential(0, 0), shift - 1.5 * pair, 1e-15);
    alpha(0, 0) = std::nextafter(n, 0.);
    potential.fill(0.);
    EXPECT_EQ(term.add(basis, grid, alpha, beta, potential), 0.);
    EXPECT_EQ(potential(0, 0), 0.);
}

} // namespace
} // namespace ATV::cpu::scf::internal
