/// @file tests/cpu/semiempirical/internal/test_gfn2_spin.cpp
/// @brief On-site collinear spin energy and potential in Hartree.

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/internal/gfn2_spin.h"

namespace
{
using ATV::cpu::semiempirical::basis_data::Gfn2ElementRow;
using ATV::cpu::semiempirical::basis_data::kGfn2Elements;
using ATV::cpu::semiempirical::internal::gfn2_spin;

TEST(Gfn2Spin, Gfn2SpinContractsFullyAlignedValenceShells)
{
    // tblite 0.8.0 GFN2-xTB, isolated atoms at the origin, temperature 0,
    // accuracy 0.0005, 250 iterations, SAD. H (charge 0, uhf 1) and C, N+,
    // O2+, F3+ (uhf 4). Difference in Result.get("energy") [Eh] between
    // spin-polarization scales 1 and 0. One aligned electron per AO fixes
    // the density. P4- and S3- (uhf 9) additionally fill all five d orbitals
    // at accuracy 0.0001, max-iter 500.
    constexpr std::array<double, 3> aligned{1., 3., 5.};
    std::array<double, 3> b{};
    constexpr std::array<int, 7> z{1, 6, 7, 8, 9, 15, 16};
    constexpr std::array<double, 7> expected{-0.035812500000000025, -0.1923625, -0.2135625000000001,
                                             -0.23147650000000008,  -0.2466735, -0.5373300000000003,
                                             -0.5511364999999996};
    constexpr std::array unsupported{3, 5, 11, 17, 35, 53};
    static_assert(std::size(kGfn2Elements) == z.size() + unsupported.size());
    for (int number : unsupported)
    {
        const auto* row = std::ranges::find(kGfn2Elements, number, &Gfn2ElementRow::z);
        ASSERT_NE(row, std::end(kGfn2Elements));
        const auto count = static_cast<std::size_t>(row->n_shell);
        EXPECT_THROW(gfn2_spin(*row, 1., std::span(aligned).first(count), std::span(b).first(count)),
                     std::invalid_argument);
    }
    for (std::size_t i = 0; i < z.size(); ++i)
    {
        const auto* row = std::ranges::find(kGfn2Elements, z[i], &Gfn2ElementRow::z);
        ASSERT_NE(row, std::end(kGfn2Elements));
        const auto& atom = *row;
        ASSERT_EQ(atom.n_shell, atom.z == 1 ? 1 : (atom.z >= 15 ? 3 : 2));
        const auto count = static_cast<std::size_t>(atom.n_shell);
        const double energy = gfn2_spin(atom, 1., std::span(aligned).first(count), std::span(b).first(count));
        EXPECT_NEAR(energy, expected[i], 1e-14) << "Z=" << atom.z;
    }
}

TEST(Gfn2Spin, Gfn2SpinReturnsScaledDerivativeForOpposingShells)
{
    // Moradi et al., arXiv:2405.05761, Eqs. (2)-(3). For carbon,
    // b = 1/2 (W_ss - W_sp, W_sp - W_pp) and E = (b_s - b_p)/2.
    const auto* carbon = std::ranges::find(kGfn2Elements, 6, &Gfn2ElementRow::z);
    ASSERT_NE(carbon, std::end(kGfn2Elements));
    const std::array<double, 2> m{1., -1.};
    std::array<double, 2> b{};
    EXPECT_NEAR(gfn2_spin(*carbon, 0.5, m, b), -0.00078125, 1e-14);
    EXPECT_NEAR(b[0], -0.0027375, 1e-14);
    EXPECT_NEAR(b[1], -0.001175, 1e-14);
    EXPECT_EQ(gfn2_spin(*carbon, 0., m, b), 0.);
    EXPECT_EQ(b[0], 0.);
    EXPECT_EQ(b[1], 0.);
}

TEST(Gfn2Spin, Gfn2SpinMatchesStationaryEnergyDerivative)
{
    // tblite 0.8.0, PH2 geometry of GFN2.CalcForcesMatchesSpinPolarizedMolecules.
    // At scale 1, bin diag((Pα-Pβ)S) by orbital-map. Compare the contraction
    // with dE/dscale from symmetric single points at 1 ± 0.0005 (eV).
    constexpr std::array<double, 3> phosphorus{0.017022902143010648, 1.1139341285706585, -0.005729323278069025};
    constexpr std::array<double, 2> hydrogen{-0.060918528692834095, -0.06430917874276493};
    std::array<double, 3> b{};
    const auto* p = std::ranges::find(kGfn2Elements, 15, &Gfn2ElementRow::z);
    const auto* h = std::ranges::find(kGfn2Elements, 1, &Gfn2ElementRow::z);
    ASSERT_NE(p, std::end(kGfn2Elements));
    ASSERT_NE(h, std::end(kGfn2Elements));
    double energy = gfn2_spin(*p, 1., phosphorus, b);
    for (double m : hydrogen)
        energy += gfn2_spin(*h, 1., std::span(&m, 1), std::span(b).first(1));
    EXPECT_NEAR(energy * 27.211386245988, -0.26549937895481435, 1e-4);
}

TEST(Gfn2Spin, Gfn2SpinRejectsUnsupportedElementOrShells)
{
    const auto* carbon = std::ranges::find(kGfn2Elements, 6, &Gfn2ElementRow::z);
    ASSERT_NE(carbon, std::end(kGfn2Elements));
    auto atom = *carbon;
    const std::array<double, 2> m{};
    std::array<double, 2> b{};
    EXPECT_THROW(gfn2_spin(atom, 1., std::span(m).first(1), b), std::invalid_argument);
    EXPECT_THROW(gfn2_spin(atom, 1., m, std::span(b).first(1)), std::invalid_argument);
    atom.l[1] = 2;
    EXPECT_THROW(gfn2_spin(atom, 1., m, b), std::invalid_argument);
    atom.l[1] = 1;
    atom.z = 10;
    EXPECT_THROW(gfn2_spin(atom, 1., m, b), std::invalid_argument);
}

} // namespace
