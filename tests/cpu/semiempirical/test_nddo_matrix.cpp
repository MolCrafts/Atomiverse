/// @file tests/cpu/semiempirical/test_nddo_matrix.cpp
/// @brief Unit tests of cpu/semiempirical/nddo_matrix.h: `NDDODiagonalizer`
///        (`build`, `diagonalize_packed`, `pseudo_diagonalize_packed`: layout,
///        storage reuse, validation) and the dimension guard of
///        `NDDOMatrixBuilder::packed_to_dense`.
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_system.h"
#include "atomiverse/cpu/semiempirical/nddo_matrix.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

TEST(NDDODiagonalizer, DiagonalizePackedReusesOutputForSuccessiveMatrices)
{
    NDDODiagonalizer solver;
    solver.build(2);
    std::vector<double> coefficients(4);
    const auto* storage = coefficients.data();
    for (const double coupling : {1.0, -0.25, 1.0})
    {
        const std::vector<double> packed{2.0, coupling, 2.0};
        solver.diagonalize_packed(packed, coefficients);
        ASSERT_EQ(coefficients.size(), 4u);
        EXPECT_EQ(coefficients.data(), storage);
        const double eigenvalues[2] = {2.0 - std::abs(coupling), 2.0 + std::abs(coupling)};
        for (int col = 0; col < 2; ++col)
        {
            // Analytic eigenvalues and A*C=C*e fix the column/row layout.
            for (int row = 0; row < 2; ++row)
            {
                EXPECT_NEAR(2.0 * coefficients[2 * row + col] + coupling * coefficients[2 * (1 - row) + col],
                            eigenvalues[col] * coefficients[2 * row + col], 1.e-13);
            }
            for (int other = 0; other < 2; ++other)
            {
                EXPECT_NEAR(coefficients[col] * coefficients[other] + coefficients[2 + col] * coefficients[2 + other],
                            col == other ? 1.0 : 0.0, 1.e-13);
            }
        }
    }
}

TEST(NDDODiagonalizer, DiagonalizePackedFollowsRebuiltDimensionWithSortedColumns)
{
    NDDODiagonalizer solver;
    std::vector<double> coefficients;
    for (const int n : {3, 2, 3})
    {
        solver.build(n);
        std::vector<double> packed(static_cast<std::size_t>(n) * (n + 1) / 2, 0.0);
        for (int i = 0; i < n; ++i)
            packed[packed_index(i, i)] = 2.0 + i;
        solver.diagonalize_packed(packed, coefficients);
        ASSERT_EQ(coefficients.size(), static_cast<std::size_t>(n) * n);
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
                EXPECT_NEAR(std::abs(coefficients[i * n + j]), i == j ? 1.0 : 0.0, 1.e-14);
        }
    }
}

TEST(NDDOMatrixBuilder, PackedToDenseRejectsOverflowingDimension)
{
    ATV::cpu::linalg::RealMatrix dense;
    EXPECT_THROW(NDDOMatrixBuilder{}.packed_to_dense({}, std::numeric_limits<int>::max(), dense), std::runtime_error);
}

TEST(NDDODiagonalizer, BuildRejectsInvalidDimensionAndKeepsBuiltSize)
{
    NDDODiagonalizer solver;
    const std::vector<double> packed{2.0, 1.0, 2.0};
    std::vector<double> coefficients(4, 731.0);
    EXPECT_THROW(solver.build(0), std::invalid_argument);
    EXPECT_THROW(solver.build(std::numeric_limits<int>::max()), std::invalid_argument);
    solver.build(2);
    EXPECT_NO_THROW(solver.diagonalize_packed(packed, coefficients));
    // An invalid new dimension must not invalidate the already-built size.
    EXPECT_THROW(solver.build(-1), std::invalid_argument);
    EXPECT_NO_THROW(solver.diagonalize_packed(packed, coefficients));
}

TEST(NDDODiagonalizer, DiagonalizePackedRejectsInvalidInputAndCanRetry)
{
    NDDODiagonalizer solver;
    const std::vector<double> packed{2.0, 1.0, 2.0};
    std::vector<double> coefficients(4, 731.0);
    EXPECT_THROW(solver.diagonalize_packed(packed, coefficients), std::runtime_error);
    solver.build(2);
    const std::vector<double> wrong_size{1.0};
    EXPECT_THROW(solver.diagonalize_packed(wrong_size, coefficients), std::runtime_error);
    auto invalid = packed;
    invalid[1] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(solver.diagonalize_packed(invalid, coefficients), std::runtime_error);
    for (double value : coefficients)
        EXPECT_EQ(value, 731.0);
    EXPECT_NO_THROW(solver.diagonalize_packed(packed, coefficients));
    for (double value : coefficients)
        EXPECT_TRUE(std::isfinite(value));
}

TEST(NDDODiagonalizer, PseudoDiagonalizePackedKeepsEigenvectorsAndOrthonormality)
{
    // 4x4, two occupied orbitals with a 2 eV gap.
    const int n = 4;
    const std::vector<double> fock{-3.0, 0.1, -2.5, 0.0, 0.2, 1.0, 0.05, 0.0, 0.1, 2.0};
    NDDODiagonalizer solver;
    solver.build(n);
    std::vector<double> c(16, 731.0);
    EXPECT_FALSE(solver.pseudo_diagonalize_packed(fock, 2, 0.5, c));
    EXPECT_EQ(c, std::vector<double>(16, 731.0));
    std::vector<double> exact;
    solver.diagonalize_packed(fock, exact);
    std::vector<double> rotated;
    // At self-consistency (F_ov = 0) the step is the identity.
    ASSERT_TRUE(solver.pseudo_diagonalize_packed(fock, 2, 0.5, rotated));
    for (std::size_t k = 0; k < 16; ++k)
        EXPECT_NEAR(rotated[k], exact[k], 1e-12);
    EXPECT_FALSE(solver.pseudo_diagonalize_packed(fock, 2, 1e3, rotated));
    EXPECT_FALSE(solver.pseudo_diagonalize_packed(fock, 0, 0.5, rotated));
    // A perturbed operator: the rotated set stays orthonormal and its
    // occupied-virtual coupling shrinks.
    auto perturbed = fock;
    perturbed[packed_index(2, 0)] += 0.2;
    perturbed[packed_index(3, 1)] -= 0.15;
    auto coupling = [&](const std::vector<double>& cr) {
        double largest = 0.0;
        for (int i = 0; i < 2; ++i)
        {
            for (int a = 2; a < 4; ++a)
            {
                double f = 0.0;
                for (int mu = 0; mu < n; ++mu)
                {
                    for (int nu = 0; nu < n; ++nu)
                        f += cr[mu * n + i] * perturbed[packed_index(mu, nu)] * cr[nu * n + a];
                }
                largest = std::max(largest, std::abs(f));
            }
        }
        return largest;
    };
    const double before = coupling(exact);
    ASSERT_TRUE(solver.pseudo_diagonalize_packed(perturbed, 2, 0.5, rotated));
    EXPECT_LT(coupling(rotated), 0.2 * before);
    for (int p = 0; p < n; ++p)
    {
        for (int q = 0; q < n; ++q)
        {
            double s = 0.0;
            for (int mu = 0; mu < n; ++mu)
                s += rotated[mu * n + p] * rotated[mu * n + q];
            EXPECT_NEAR(s, p == q ? 1.0 : 0.0, 1e-12);
        }
    }
}

TEST(NDDODiagonalizer, SpectrumPackedUsesSortedRootsAndDiscardsOrbitals)
{
    NDDODiagonalizer solver;
    std::vector<double> energies;
    std::vector<double> occupations;
    std::vector<double> coefficients;
    energies.reserve(3);
    occupations.reserve(3);
    for (const int n : {2, 3, 2})
    {
        solver.build(n);
        // The coupled pair has roots 2 +/- 1 eV. A third level lies below both.
        std::vector<double> fock{2, 1, 2};
        if (n == 3)
            fock.insert(fock.end(), {0, 0, -4});
        solver.diagonalize_packed(fock, coefficients);
        EXPECT_DOUBLE_EQ(solver.spectrum_packed(fock, 1, 2, energies, occupations), n == 2 ? 2.0 : 5.0);
        EXPECT_EQ(energies, n == 2 ? std::vector<double>({1, 3}) : std::vector<double>({-4, 1, 3}));
        EXPECT_EQ(occupations, n == 2 ? std::vector<double>({2, 0}) : std::vector<double>({2, 0, 0}));
        EXPECT_FALSE(solver.pseudo_diagonalize_packed(fock, 1, 0.1, coefficients));
    }
}

TEST(NDDODiagonalizer, SpectrumPackedRejectsInvalidInputsAndCanRetry)
{
    NDDODiagonalizer solver;
    std::vector<double> energies;
    std::vector<double> occupations;
    const std::vector<double> fock{-1, 0, 4};
    EXPECT_THROW(solver.spectrum_packed(fock, 0, 1, energies, occupations), std::runtime_error);
    solver.build(2);
    EXPECT_THROW(solver.spectrum_packed({1}, 1, 1, energies, occupations), std::runtime_error);
    EXPECT_THROW(solver.spectrum_packed(fock, 3, 1, energies, occupations), std::invalid_argument);
    EXPECT_THROW(solver.spectrum_packed(fock, 1, 0, energies, occupations), std::invalid_argument);
    EXPECT_THROW(solver.spectrum_packed({1, std::numeric_limits<double>::infinity(), 2}, 1, 1, energies, occupations),
                 std::runtime_error);
    for (int occupied : {0, 2})
    {
        EXPECT_TRUE(std::isnan(solver.spectrum_packed(fock, occupied, 1, energies, occupations)));
        EXPECT_EQ(energies, std::vector<double>({-1, 4}));
        EXPECT_EQ(occupations, std::vector<double>(2, occupied == 0 ? 0.0 : 1.0));
    }
}
