/// @file tests/cpu/scf/internal/test_ci_engine.cpp
/// @brief Unit tests of the determinant-CI free functions of
///        cpu/scf/internal/ci_engine.h (namespace ATV::cpu::scf).
///
/// The Slater-Condon evaluators are pinned against hand-computed matrix
/// elements.
///
/// Convention judge (test OppositeSpinDoubleElementUsesCanonicalIntegralOrder):
/// the canonical fci evaluator returns the opposite-spin double element as (pa ra|qb sb) =
/// g(pa,ra,qb,sb). g(ra,pa,sb,qb) is equal ONLY when the integral tensor obeys
/// real (pq|rs)=(qp|sr) symmetry. The symmetric g used here pins the canonical value.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/scf/internal/ci_engine.h"

namespace
{

namespace scf = ATV::cpu::scf;

TEST(DenseCiWorkspace, DiagonalizeSelectsLowestEigenpairsInOrder)
{
    // The two 2x2 blocks have equal diagonals and unit coupling.
    // Their symmetric and antisymmetric vectors have energies d +/- 1.
    scf::internal::DenseCiWorkspace ci;
    ci.prepare(2, 1, 1);
    ci.matrix = {{2., 1., 0., 0.}, {1., 2., 0., 0.}, {0., 0., -2., 1.}, {0., 0., 1., -2.}};
    ci.diagonalize(2);
    EXPECT_NEAR(ci.ground.energy, -3., 1e-12);
    EXPECT_NEAR(ci.eigenvalues[1], -1., 1e-12);
    EXPECT_NEAR(std::abs(ci.ground.c(2) - ci.ground.c(3)), std::sqrt(2.), 1e-12);
    EXPECT_NEAR(std::abs(ci.matrix(1, 2) + ci.matrix(1, 3)), std::sqrt(2.), 1e-12);
}

// 2-spatial-orbital / 2-electron hand case.
//   h = [[-1.0, 0.1], [0.1, -0.5]]
xt::xtensor<double, 2> make_h2()
{
    xt::xtensor<double, 2> h = xt::zeros<double>({2, 2});
    h(0, 0) = -1.0;
    h(1, 1) = -0.5;
    h(0, 1) = 0.1;
    h(1, 0) = 0.1;
    return h;
}

// Symmetric chemist ERIs (pq|rs) = g(p,q,r,s):
//   (00|00)=0.6  (11|11)=0.5
//   J01 = (00|11) = (11|00) = 0.3
//   K01 = (01|01) = (10|10) = (01|10) = (10|01) = 0.1
//   (00|01)&perms = 0.15    (11|01)&perms = 0.05
xt::xtensor<double, 4> make_g2()
{
    xt::xtensor<double, 4> g = xt::zeros<double>({2, 2, 2, 2});
    g(0, 0, 0, 0) = 0.6;
    g(1, 1, 1, 1) = 0.5;
    // J01 (Coulomb)
    g(0, 0, 1, 1) = 0.3;
    g(1, 1, 0, 0) = 0.3;
    // K01 (exchange) — 4 symmetric permutations
    g(0, 1, 0, 1) = 0.1;
    g(1, 0, 1, 0) = 0.1;
    g(0, 1, 1, 0) = 0.1;
    g(1, 0, 0, 1) = 0.1;
    // (00|01) family
    g(0, 0, 0, 1) = 0.15;
    g(0, 0, 1, 0) = 0.15;
    g(0, 1, 0, 0) = 0.15;
    g(1, 0, 0, 0) = 0.15;
    // (11|01) family
    g(1, 1, 0, 1) = 0.05;
    g(1, 1, 1, 0) = 0.05;
    g(0, 1, 1, 1) = 0.05;
    g(1, 0, 1, 1) = 0.05;
    return g;
}

constexpr double kVnuc = 0.7;

// Bitstrings: bit r set == spatial orbital r occupied in that spin channel.
constexpr std::uint64_t kOrb0 = 0b01ull; // one electron in orbital 0
constexpr std::uint64_t kOrb1 = 0b10ull; // one electron in orbital 1

} // namespace

// (a) diagonal element of |0a 0b> (both electrons in orbital 0).
//     E = v_nuc + 2 h00 + (00|00) = 0.7 - 2.0 + 0.6 = -0.7
TEST(CiEngine, DiagonalElementMatchesHandComputedGroundDeterminant)
{
    const double e = scf::diagonal_element(kOrb0, kOrb0, make_h2(), make_g2(), kVnuc);
    EXPECT_NEAR(e, -0.7, 1e-12);
}

// ci_element must dispatch the zero-excitation case to the same value.
TEST(CiEngine, CiElementDispatchesZeroExcitationToDiagonal)
{
    const double ce = scf::ci_element(kOrb0, kOrb0, kOrb0, kOrb0, make_h2(), make_g2(), kVnuc);
    EXPECT_NEAR(ce, -0.7, 1e-12);
}

// (b) single-excitation element WITH a Jordan-Wigner sign flip.
//     3-orbital source string {0,1} -> {1,2}: the 0->2 hop crosses occupied
//     orbital 1, so the JW parity is -1. Opposite channel empty.
//     v = h02 + (0 2|1 1) - (0 1|1 2) = 0.1 + 0.4 - 0.2 = 0.3
//     result = sign(-1) * 0.3 = -0.3
TEST(CiEngine, SingleElementAppliesJordanWignerSignFlip)
{
    xt::xtensor<double, 2> h = xt::zeros<double>({3, 3});
    h(0, 2) = 0.1;
    xt::xtensor<double, 4> g = xt::zeros<double>({3, 3, 3, 3});
    g(0, 2, 1, 1) = 0.4; // same-spin spectator Coulomb (0 2|1 1)
    g(0, 1, 1, 2) = 0.2; // same-spin spectator exchange (0 1|1 2)

    const std::uint64_t same_i = 0b011ull; // orbitals 0,1 occupied (det I)
    const std::uint64_t same_j = 0b110ull; // orbitals 1,2 occupied (det J)
    const std::uint64_t other = 0ull;      // opposite spin channel empty

    const double e = scf::single_element(same_i, same_j, other, h, g);
    EXPECT_NEAR(e, -0.3, 1e-12);
}

// (c) opposite-spin double excitation via ci_element dispatch.
//     I = |0a 0b>, J = |1a 1b>: both channels excite 0->1. Only the direct
//     Coulomb term survives; canonical (fci) value is (pa ra|qb sb) =
//     (0 1|0 1) = g(0,1,0,1) = K01 = 0.1. Both JW signs are +1.
TEST(CiEngine, CiElementDispatchesOppositeSpinDouble)
{
    const std::uint64_t ai = kOrb0;
    const std::uint64_t bi = kOrb0; // bra I
    const std::uint64_t aj = kOrb1;
    const std::uint64_t bj = kOrb1; // ket J

    const double e = scf::ci_element(ai, bi, aj, bj, make_h2(), make_g2(), kVnuc);
    EXPECT_NEAR(e, 0.1, 1e-12);
}

// The direct evaluator on the same pair pins the canonical g(pa,ra,qb,sb)
// ordering.
TEST(CiEngine, OppositeSpinDoubleElementUsesCanonicalIntegralOrder)
{
    const std::uint64_t ai = kOrb0;
    const std::uint64_t bi = kOrb0; // bra I
    const std::uint64_t aj = kOrb1;
    const std::uint64_t bj = kOrb1; // ket J

    const double ed = scf::opposite_spin_double_element(ai, aj, bi, bj, make_g2());
    EXPECT_NEAR(ed, 0.1, 1e-12);
}

// (basics) single alpha excitation with NO sign flip, via ci_element.
//     I = |0a 0b>, J = |1a 0b>: alpha 0->1, beta spectator in orbital 0.
//     v = h01 + (0 1|0 0)_opposite = 0.1 + 0.15 = 0.25; JW sign +1.
TEST(CiEngine, CiElementDispatchesSingleExcitationWithoutSignFlip)
{
    const std::uint64_t ai = kOrb0;
    const std::uint64_t bi = kOrb0;
    const std::uint64_t aj = kOrb1;
    const std::uint64_t bj = kOrb0;

    const double e = scf::ci_element(ai, bi, aj, bj, make_h2(), make_g2(), kVnuc);
    EXPECT_NEAR(e, 0.25, 1e-12);
}

// (d) combinatorics: choose.
TEST(CiEngine, ChooseCountsCombinations)
{
    EXPECT_EQ(scf::choose(4, 2), 6);
    EXPECT_EQ(scf::choose(2, 1), 2);
    EXPECT_EQ(scf::choose(1, 1), 1);
    EXPECT_EQ(scf::choose(4, 0), 1);
    EXPECT_EQ(scf::choose(4, 5), 0); // k > n -> 0 (range guard, no fallback)
}

// (d') combinatorics: enumerate_strings.
TEST(CiEngine, EnumerateStringsListsAscendingStringsOfFixedPopcount)
{
    const std::vector<std::uint64_t> s = scf::enumerate_strings(4, 2);
    ASSERT_EQ(s.size(), static_cast<std::size_t>(6));
    for (std::size_t i = 0; i < s.size(); ++i)
    {
        EXPECT_EQ(__builtin_popcountll(s[i]), 2);
        if (i > 0)
        {
            EXPECT_LT(s[i - 1], s[i]);
        } // ascending integer order
    }
}

// (e) Jordan-Wigner single-hop parity sign.
TEST(CiEngine, JwSingleSignCountsOccupiedOrbitalsCrossed)
{
    // 0 -> 1, nothing occupied strictly between -> +1.
    EXPECT_EQ(scf::jw_single_sign(0b001ull, 0, 1), 1);
    // 0 -> 2 with orbital 1 occupied in the source -> one crossing -> -1.
    EXPECT_EQ(scf::jw_single_sign(0b011ull, 0, 2), -1);
    // 0 -> 2 with orbital 1 EMPTY in the source -> +1.
    EXPECT_EQ(scf::jw_single_sign(0b101ull, 0, 2), 1);
    // 0 -> 3 with orbital 1 occupied, orbital 2 empty -> one crossing -> -1.
    EXPECT_EQ(scf::jw_single_sign(0b1011ull, 0, 3), -1);
}

TEST(CiEngine, CiDimensionChecksCompleteSectorBeforeEnumeration)
{
    EXPECT_EQ(scf::ci_dimension(7, 4, 4), 1225);
    EXPECT_EQ(scf::ci_dimension(14, 0, 0), 1);
    EXPECT_THROW(scf::ci_dimension(0, 0, 0), std::invalid_argument);
    EXPECT_THROW(scf::ci_dimension(2, -1, 1), std::invalid_argument);
    EXPECT_THROW(scf::ci_dimension(2, 1, 3), std::invalid_argument);
    EXPECT_THROW(scf::ci_dimension(15, 1, 1), std::invalid_argument);
    EXPECT_THROW(scf::ci_dimension(10, 2, 2), std::invalid_argument);
}

TEST(CiEngine, DenseCiSolveMeasuresNormalizedGroundState)
{
    scf::CiDiagnostics state{};
    const auto sol = scf::internal::dense_ci_solve(make_h2(), make_g2(), kVnuc, 1, 1, &state);
    EXPECT_EQ(sol.c.size(), 4u);
    EXPECT_LE(state.residual, 1e-10);
    EXPECT_NEAR(state.alpha, 1., 1e-10);
    EXPECT_NEAR(state.beta, 1., 1e-10);
    scf::internal::dense_ci_solve(make_h2(), make_g2(), kVnuc, 2, 2, &state);
    EXPECT_EQ(state.residual, 0.);
    EXPECT_EQ(state.alpha, 2.);
    EXPECT_EQ(state.beta, 2.);
}

TEST(CiEngine, CiElementAppliesDoubleParityAndRejectsTriples)
{
    xt::xtensor<double, 2> h = xt::zeros<double>({5, 5});
    xt::xtensor<double, 4> g = xt::zeros<double>({5, 5, 5, 5});
    // Symmetric pair products (pq|rs) = L_pq L_rs.
    h(0, 3) = h(3, 0) = 2;
    h(2, 4) = h(4, 2) = 3;
    h(0, 4) = h(4, 0) = 1;
    h(2, 3) = h(3, 2) = 4;
    for (int p = 0; p < 5; ++p)
    {
        for (int q = 0; q < 5; ++q)
        {
            for (int r = 0; r < 5; ++r)
            {
                for (int s = 0; s < 5; ++s)
                    g(p, q, r, s) = h(p, q) * h(r, s);
            }
        }
    }
    // 0 -> 3 crosses two electrons, then 2 -> 4 crosses one.
    EXPECT_EQ(scf::ci_element(7, 4, 26, 4, h, g, 0), -(6 - 4));
    // Alpha 0 -> 3 crosses one, beta 2 -> 4 crosses none.
    EXPECT_EQ(scf::ci_element(3, 4, 10, 16, h, g, 0), -6);
    EXPECT_EQ(scf::ci_element(7, 4, 26, 16, h, g, 0), 0);
}

TEST(CiEngine, CiMatrixUsesBetaMinorOrderAndSymmetricShiftedEntries)
{
    const auto matrix = scf::ci_matrix({1, 2}, {1, 2}, make_h2(), make_g2(), kVnuc);
    EXPECT_NEAR(matrix(0, 0), -1.4 + kVnuc, 1e-14);
    EXPECT_NEAR(matrix(0, 1), 0.25, 1e-14);
    EXPECT_NEAR(matrix(3, 0), 0.1, 1e-14);
    EXPECT_EQ(matrix(0, 3), matrix(3, 0));
    const auto one = scf::ci_matrix({0}, {1, 2}, make_h2(), make_g2(), 0);
    EXPECT_EQ(one(1, 1), -0.5);
}

TEST(CiEngine, MakeRdm12IncludesBothOrdersOfSameSpinSpectator)
{
    // Single excitation 1 -> 2 with orbital 0 occupied in both determinants.
    for (bool alpha : {true, false})
    {
        scf::CiSolution sol;
        sol.alphas = sol.betas = {0};
        (alpha ? sol.alphas : sol.betas) = {3, 5};
        sol.c = {0.6, 0.8};
        xt::xtensor<double, 2> one;
        xt::xtensor<double, 4> two;
        scf::make_rdm12(sol, 3, one, two);
        const auto* one_data = one.data();
        const auto* two_data = two.data();
        scf::make_rdm12(sol, 3, one, two);
        EXPECT_EQ(one_data, one.data());
        EXPECT_EQ(two_data, two.data());
        EXPECT_NEAR(one(2, 1), 0.48, 1e-14);
        EXPECT_DOUBLE_EQ(two(2, 1, 0, 0), 0.48);
        EXPECT_DOUBLE_EQ(two(0, 0, 2, 1), 0.48);
        EXPECT_DOUBLE_EQ(two(2, 0, 0, 1), -0.48);
        EXPECT_DOUBLE_EQ(two(0, 1, 2, 0), -0.48);
    }
}
