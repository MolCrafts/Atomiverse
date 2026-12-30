/// @file tests/cpu/gpw/internal/test_shell_projection.cpp
/// @brief Symmetric Löwdin projections of analytic orbitals and silica bands.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <numeric>
#include <vector>

#include "atomiverse/cpu/gpw/internal/shell_projection.h"
#include "support/reference.h"

using ATV::cpu::gpw::internal::GpwAtom;
using ATV::cpu::gpw::internal::ShellProjection;
using ATV::cpu::linalg::CplxMatrix;

namespace
{
// exp(-r²) has squared norm (pi/2)^(3/2).
GpwAtom atom(int z, double scale)
{
    GpwAtom a;
    a.z = z;
    a.basis_l = {0};
    a.basis = {{{1.0, {0, 0, 0}, {0, 0, 0}, scale * std::pow(2 / std::numbers::pi, 0.75)}}};
    return a;
}
} // namespace

TEST(ShellProjection, WeightsUndoIndependentScalesAndPreserveRotatedTrace)
{
    using namespace std::complex_literals;
    // Normalized S has off-diagonal 4i/5. Its positive root is
    // [[2,i],[-i,2]]/sqrt(5). Gram-Schmidt columns start at e1.
    for (const double scale : {1.0, 3.0})
    {
        const ShellProjection projection({atom(8, scale), atom(14, 1 / scale)});
        const CplxMatrix metric{{scale * scale, 0.8i}, {-0.8i, 1 / (scale * scale)}};
        const CplxMatrix c{{1 / scale, -4.0i / (3 * scale)}, {0.0, 5 * scale / 3}};
        const auto weights = projection.weights(metric, c);
        EXPECT_NEAR(weights[0][0], 0.8, 1e-13);
        EXPECT_NEAR(weights[0][1], 0.2, 1e-13);
        EXPECT_NEAR(weights[1][0], 0.2, 1e-13);
        EXPECT_NEAR(weights[1][1], 0.8, 1e-13);
        auto rotated = c;
        for (int row = 0; row < 2; ++row)
        {
            rotated(row, 0) = (c(row, 0) + 1i * c(row, 1)) / std::numbers::sqrt2;
            rotated(row, 1) = (c(row, 0) - 1i * c(row, 1)) / std::numbers::sqrt2;
        }
        const auto block = projection.weights(metric, rotated);
        for (int ch = 0; ch < 2; ++ch)
            EXPECT_NEAR(block[0][ch] + block[1][ch], 1, 1e-13);
    }
}

// CP2K 2026.2 Quickstep ENERGY, periodic 16 Bohr cube. Si (8,8,8), O (8,8,5)
// and O (8,8,11) in Bohr. UKS singlet, PBE, DZVP-MOLOPT-GTH, GTH-PBE-q4/q6,
// analytic CORE_PPL, EPS_DEFAULT 1e-12, one 400 Ry grid, REL_CUTOFF 40.
// CORE guess, STANDARD diagonalization, ADDED_MOS -1, EPS_EIGVAL 1e-8,
// EPS_SCF 1e-10, Broyden (ALPHA 0.4, NBROYDEN 12, EPS_DIIS 1e-14).
TEST(ShellProjection, WeightsMatchSilicaSpinAndDegenerateShellTraces)
{
    // AO_MATRICES OVERLAP (15 decimals), then final MO EIGENVECTORS
    // (12 decimals), alpha and beta. Rows are normalized spherical AOs.
    constexpr std::size_t n = 39;
    using Matrix = std::array<std::array<double, n>, n>;
    const auto matrices = atv_test::Reference::load<std::array<Matrix, 3>>("gpw_pdos_orbitals");
    // MO energies [Ha] and DOS NLUMO -1, PDOS COMPONENTS FALSE:
    // Total, s, p, d for Si then O in each .pdos row.
    using Spin = std::array<std::array<double, 9>, n>;
    const auto pin = atv_test::Reference::load<std::array<Spin, 2>>("gpw_pdos_1");

    // Only the isolated norms and shell tags enter the projection. The
    // printed periodic overlap already contains all inter-atom terms.
    std::vector<GpwAtom> atoms{atom(14, 1), atom(8, 1), atom(8, 1)};
    for (auto& a : atoms)
    {
        a.basis_l = {0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2};
        a.basis.resize(a.basis_l.size(), a.basis.front());
    }
    const ShellProjection projection(atoms);
    const std::vector<std::array<int, 2>> channels{{14, 0}, {14, 1}, {14, 2}, {8, 0}, {8, 1}, {8, 2}};
    ASSERT_EQ(projection.channels(), channels);
    auto metric = CplxMatrix::from_shape({n, n});
    auto panel = CplxMatrix::from_shape({n, 2 * n});
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            metric(i, j) = matrices[0][i][j];
            panel(i, j) = matrices[1][i][j];
            panel(i, n + j) = matrices[2][i][j];
        }
    }
    const auto weights = projection.weights(metric, panel);
    ASSERT_EQ(weights.size(), 2 * n);
    for (std::size_t spin = 0; spin < pin.size(); ++spin)
    {
        SCOPED_TRACE(spin);
        const auto& levels = pin[spin];
        double states = 0;
        ASSERT_TRUE(std::ranges::is_sorted(levels, {}, [](const auto& row) { return row[0]; }));
        std::size_t groups = 0;
        for (std::size_t first = 0; first < n;)
        {
            SCOPED_TRACE(first);
            // The trace is invariant to rotations within a degenerate space.
            // Bound the full spread to avoid chaining small adjacent gaps.
            std::size_t end = first + 1;
            while (end < n && levels[end][0] - levels[first][0] <= 1e-7)
                ++end;
            std::array<double, 8> trace{};
            std::array<double, 8> expected{};
            for (std::size_t band = first; band < end; ++band)
            {
                const auto& row = weights[spin * n + band];
                ASSERT_EQ(row.size(), channels.size());
                EXPECT_NEAR(std::accumulate(row.begin(), row.end(), 0.), 1., 1e-10);
                for (std::size_t ch = 0; ch < row.size(); ++ch)
                {
                    EXPECT_GE(row[ch], 0.);
                    const std::size_t offset = 4 * (ch / 3);
                    trace[offset] += row[ch];
                    trace[offset + 1 + ch % 3] += row[ch];
                }
                for (std::size_t j = 0; j < expected.size(); ++j)
                    expected[j] += levels[band][j + 1];
            }
            for (std::size_t j = 0; j < trace.size(); ++j)
                EXPECT_NEAR(trace[j], expected[j], 1e-5) << "column " << j;
            EXPECT_NEAR(trace[0] + trace[4], static_cast<double>(end - first), 1e-10);
            states += trace[0] + trace[4];
            first = end;
            ++groups;
        }
        EXPECT_EQ(groups, 30u);
        EXPECT_NEAR(states, 39., 1e-10);
    }
}

TEST(ShellProjection, WeightsKeepOnlyTheSuppliedColumnAtRankOne)
{
    const ShellProjection projection({atom(1, 1), atom(8, 1)});
    const CplxMatrix metric{{1., 1.}, {1., 1.}};
    auto column = CplxMatrix::from_shape({2, 1});
    column.fill(0.5);
    const auto weights = projection.weights(metric, column);
    ASSERT_EQ(weights.size(), 1u);
    EXPECT_NEAR(weights[0][0], 0.5, 1e-13);
    EXPECT_NEAR(weights[0][1], 0.5, 1e-13);
}

TEST(ShellProjection, ConstructorRejectsMissingAndInvalidTagsAndZeroNorm)
{
    auto a = atom(8, 1);
    a.basis_l.clear();
    EXPECT_THROW((void)ShellProjection({a}), std::invalid_argument);
    a.basis_l = {-1};
    EXPECT_THROW((void)ShellProjection({a}), std::invalid_argument);
    EXPECT_THROW((void)ShellProjection({atom(1, 0)}), std::invalid_argument);
}

TEST(ShellProjection, WeightsRejectInconsistentDimensionsAndIndefiniteMetric)
{
    const ShellProjection projection({atom(1, 1), atom(8, 1)});
    const CplxMatrix bad{{1., 2.}, {2., 1.}};
    EXPECT_THROW((void)projection.weights(bad, bad), std::runtime_error);
    EXPECT_THROW((void)projection.weights(bad, CplxMatrix::from_shape({1, 2})), std::invalid_argument);
}
