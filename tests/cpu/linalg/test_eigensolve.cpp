/// @file tests/cpu/linalg/test_eigensolve.cpp
/// @brief Unit tests of cpu/linalg/eigensolve.h: the classes
///        `GeneralizedEigenSolver` and `CanonicalOrth`, and the free functions
///        `sym_power`, `eig_nonsymmetric` and `natural_orbitals` (suite
///        `Eigensolve`).
///
/// Fixtures are exact hard-coded literals (SPD 2×2 from a 3-4-5 Givens rotation,
/// upper-triangular and skew 2×2 for the nonsymmetric spectra, a 4×4 Givens
/// product Q for the canonical orthogonalization). Tolerances:
/// sym_power identities ≤1e-12 (LAPACK dsyevd is bitwise-exact on these 2×2s);
/// eig eigenvalue / eigenvector residuals ≤1e-12.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/linalg/eigensolve.h"

namespace linalg = ATV::cpu::linalg;
using linalg::CanonicalOrth;
using linalg::RealMatrix;
using linalg::RealVector;

namespace
{

/// 2×2 matrix from row-major literals (0,0)=a (0,1)=b (1,0)=c (1,1)=d.
RealMatrix mat2(double a, double b, double c, double d)
{
    RealMatrix m = xt::zeros<double>({static_cast<std::size_t>(2), static_cast<std::size_t>(2)});
    m(0, 0) = a;
    m(0, 1) = b;
    m(1, 0) = c;
    m(1, 1) = d;
    return m;
}

/// max_ij |A_ij - B_ij| over equal-shape 2×2 matrices.
double max_abs_diff(const RealMatrix& a, const RealMatrix& b)
{
    double dev = 0.0;
    for (std::size_t i = 0; i < 2; ++i)
    {
        for (std::size_t j = 0; j < 2; ++j)
            dev = std::max(dev, std::abs(a(i, j) - b(i, j)));
    }
    return dev;
}

/// SPD S = U diag(4,9) Uᵀ built from a hard-coded 3-4-5 Givens rotation
/// (c=0.8, s=0.6 ⇒ c²+s²=1). Eigenvalues are exactly {4,9}; trace 13, det 36.
RealMatrix rotated_spd_4_9()
{
    RealMatrix u = mat2(0.8, -0.6, 0.6, 0.8);
    RealMatrix d = mat2(4.0, 0.0, 0.0, 9.0);
    RealMatrix ut(xt::transpose(u));
    RealMatrix ud(xt::linalg::dot(u, d));
    RealMatrix s(xt::linalg::dot(ud, ut));
    // Symmetrize away any last-bit asymmetry before the eigensolver sees it.
    const double off = 0.5 * (s(0, 1) + s(1, 0));
    s(0, 1) = off;
    s(1, 0) = off;
    return s;
}

/// SPD, non-orthogonal 3×3 overlap (unit diagonal, eigenvalues > 0).
RealMatrix overlap_3x3() { return RealMatrix{{1.0, 0.4, 0.2}, {0.4, 1.0, 0.3}, {0.2, 0.3, 1.0}}; }

/// Closed-shell P = 2 C Cᵀ of two S-orthonormal orbitals C = V (VᵀSV)^{-1/2}.
RealMatrix closed_shell_density(const RealMatrix& S, RealMatrix& C)
{
    const RealMatrix V{{1.0, 0.0}, {0.5, 1.0}, {0.0, 0.3}};
    const RealMatrix VtSV = xt::linalg::dot(xt::transpose(V), xt::linalg::dot(S, V));
    C = xt::linalg::dot(V, linalg::sym_power(VtSV, -0.5));
    return 2.0 * xt::linalg::dot(C, xt::transpose(C));
}

/// Injected near-null eigenvalue (dimensionless overlap eigenvalue).
constexpr double kTinyEig = 1e-12;
/// Default linear-dependence threshold from the spec (method-member default).
constexpr double kTau = 1e-8;

/// 4x4 Givens rotation in the (i,j) plane with literal cosine/sine.
RealMatrix givens4(int i, int j, double c, double s)
{
    RealMatrix g = xt::eye<double>(4);
    g(i, i) = c;
    g(j, j) = c;
    g(i, j) = -s;
    g(j, i) = s;
    return g;
}

/// Fixed hand-written orthogonal Q: product of three Pythagorean-triple
/// Givens rotations (3-4-5 twice, 7-24-25 once), so every literal is a
/// short decimal and Q^T Q = I holds to machine precision.
RealMatrix make_q()
{
    RealMatrix q01 = givens4(0, 1, 0.8, 0.6);
    RealMatrix q12 = givens4(1, 2, 0.6, 0.8);
    RealMatrix q23 = givens4(2, 3, 0.28, 0.96);
    RealMatrix q01_12(xt::linalg::dot(q01, q12));
    return RealMatrix(xt::linalg::dot(q01_12, q23));
}

/// Symmetric positive-semi-definite S = Q diag(d) Q^T, explicitly
/// symmetrized so the eigensolver input carries no last-bit asymmetry.
RealMatrix make_spd(const std::array<double, 4>& d)
{
    RealMatrix q = make_q();
    RealMatrix qd = q;
    for (std::size_t i = 0; i < 4; ++i)
    {
        for (std::size_t j = 0; j < 4; ++j)
            qd(i, j) = q(i, j) * d[j];
    }
    RealMatrix qt(xt::transpose(q));
    RealMatrix s(xt::linalg::dot(qd, qt));
    for (std::size_t i = 0; i < 4; ++i)
    {
        for (std::size_t j = i + 1; j < 4; ++j)
        {
            const double v = 0.5 * (s(i, j) + s(j, i));
            s(i, j) = v;
            s(j, i) = v;
        }
    }
    return s;
}

/// Near-singular spectrum: one direction at kTinyEig, three healthy ones.
RealMatrix make_near_singular_s() { return make_spd({1.5, 1.0, 0.5, kTinyEig}); }

/// Well-conditioned spectrum (used where 1/sqrt(s) must not amplify noise).
RealMatrix make_healthy_s() { return make_spd({1.5, 1.0, 0.5, 0.25}); }

/// Exactly diagonal S: LAPACK dsyevd returns the diagonal entries exactly
/// (zero off-diagonals -> tridiagonalization and D&C are exact), so
/// eigenvalue pins on this fixture need no reconstruction-noise allowance.
RealMatrix make_diagonal_s()
{
    RealMatrix s = xt::zeros<double>({4, 4});
    s(0, 0) = 1.5;
    s(1, 1) = 1.0;
    s(2, 2) = 0.5;
    s(3, 3) = kTinyEig;
    return s;
}

/// X^T S X, materialized step by step (no lazy views into BLAS calls).
RealMatrix xt_s_x(const RealMatrix& s, const RealMatrix& x)
{
    RealMatrix sx(xt::linalg::dot(s, x));
    RealMatrix xt(xt::transpose(x));
    return RealMatrix(xt::linalg::dot(xt, sx));
}

/// max_ij |M_ij - delta_ij|.
double max_abs_dev_from_identity(const RealMatrix& m)
{
    double dev = 0.0;
    for (std::size_t i = 0; i < m.shape(0); ++i)
    {
        for (std::size_t j = 0; j < m.shape(1); ++j)
        {
            const double target = (i == j) ? 1.0 : 0.0;
            dev = std::max(dev, std::abs(m(i, j) - target));
        }
    }
    return dev;
}

} // namespace

// ── GeneralizedEigenSolver ───────────────────────────────────────────

TEST(GeneralizedEigenSolver, SolveReusesStorageAndSatisfiesGeneralizedEquation)
{
    linalg::GeneralizedEigenSolver solver(2);
    RealMatrix h = {{2.0, 0.4}, {0.4, 3.0}};
    RealMatrix s = {{1.0, 0.1}, {0.1, 1.2}};
    const auto* values = solver.eigenvalues().data();
    const auto* vectors = solver.eigenvectors().data();
    for (int step = 0; step < 3; ++step)
    {
        h(0, 0) += 0.1;
        solver.solve(h, s);
        EXPECT_EQ(values, solver.eigenvalues().data());
        EXPECT_EQ(vectors, solver.eigenvectors().data());
        const auto& c = solver.eigenvectors();
        const auto& e = solver.eigenvalues();
        for (int i = 0; i < 2; ++i)
        {
            for (int j = 0; j < 2; ++j)
            {
                double hc = 0;
                double sc = 0;
                double norm = 0;
                for (int k = 0; k < 2; ++k)
                {
                    hc += h(i, k) * c(k, j);
                    sc += s(i, k) * c(k, j);
                    for (int l = 0; l < 2; ++l)
                        norm += c(k, i) * s(k, l) * c(l, j);
                }
                EXPECT_NEAR(hc, sc * e(j), 1e-12);
                EXPECT_NEAR(norm, i == j ? 1.0 : 0.0, 1e-12);
            }
        }
    }
}

TEST(GeneralizedEigenSolver, ConstructorRejectsNonPositiveDimension)
{
    EXPECT_THROW(linalg::GeneralizedEigenSolver(0), std::invalid_argument);
}

// A non-SPD overlap fails in LAPACK, a non-finite Fock is rejected before it,
// and the same solver succeeds once the input is fixed.
TEST(GeneralizedEigenSolver, SolveRejectsInvalidInputAndSucceedsOnRetry)
{
    linalg::GeneralizedEigenSolver solver(2);
    RealMatrix h = {{2.0, 0.0}, {0.0, 3.0}};
    RealMatrix s = {{1.0, 0.0}, {0.0, -1.0}};
    EXPECT_THROW(solver.solve(h, s), std::runtime_error);
    s(1, 1) = 1.0;
    h(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(solver.solve(h, s), std::invalid_argument);
    h(0, 0) = 2.0;
    EXPECT_NO_THROW(solver.solve(h, s));
    EXPECT_DOUBLE_EQ(solver.eigenvalues()(0), 2.0);
    EXPECT_DOUBLE_EQ(solver.eigenvalues()(1), 3.0);
}

// ── Eigensolve: sym_power ────────────────────────────────────────────

// [Basics] sym_power(S,0.5) squared reproduces S, for the diagonal
// S=diag(4,9) and for the rotated SPD with the same spectrum.
TEST(Eigensolve, SymPowerHalfSquaredReconstructsMatrix)
{
    for (const RealMatrix& s : {mat2(4.0, 0.0, 0.0, 9.0), rotated_spd_4_9()})
    {
        RealMatrix root = linalg::sym_power(s, 0.5);
        RealMatrix sq(xt::linalg::dot(root, root));
        EXPECT_LT(max_abs_diff(sq, s), 1e-12) << "sym_power(S,0.5)^2 must reconstruct S";
    }
}

// [Basics] Diagonal SPD S=diag(4,9): sym_power(S,-0.5) == diag(1/2, 1/3).
TEST(Eigensolve, SymPowerNegativeHalfIsInverseRootOfDiagonal)
{
    RealMatrix s = mat2(4.0, 0.0, 0.0, 9.0);
    RealMatrix inv_root = linalg::sym_power(s, -0.5);
    RealMatrix expected = mat2(0.5, 0.0, 0.0, 1.0 / 3.0);
    EXPECT_LT(max_abs_diff(inv_root, expected), 1e-12) << "sym_power(diag(4,9),-0.5) must be diag(1/2, 1/3)";
}

// [Basics] Rotated SPD: sym_power(S,-0.5)·sym_power(S,0.5) == I (the
// inverse-square-root identity, in operator form so no S^{-1/2} literal needed).
TEST(Eigensolve, SymPowerNegativeHalfTimesHalfIsIdentity)
{
    RealMatrix s = rotated_spd_4_9();
    RealMatrix root = linalg::sym_power(s, 0.5);
    RealMatrix inv_root = linalg::sym_power(s, -0.5);
    RealMatrix prod(xt::linalg::dot(inv_root, root));
    EXPECT_LT(max_abs_dev_from_identity(prod), 1e-12) << "sym_power(S,-0.5)·sym_power(S,0.5) must be the identity";
}

// [Edge] Ill-conditioned S=diag(1, 1e-14) with p=-0.5 and floor=1e-10: the
// floor clamps the near-null direction so every entry stays finite (no
// inf/nan), and the healthy 1.0 direction is untouched (1.0^-0.5 == 1.0).
TEST(Eigensolve, SymPowerFloorKeepsNearNullDirectionFinite)
{
    RealMatrix s = mat2(1.0, 0.0, 0.0, 1e-14);
    RealMatrix out = linalg::sym_power(s, -0.5, 1e-10);
    for (std::size_t i = 0; i < 2; ++i)
    {
        for (std::size_t j = 0; j < 2; ++j)
        {
            EXPECT_TRUE(std::isfinite(out(i, j)))
                << "sym_power with floor produced non-finite entry at (" << i << "," << j << ")";
        }
    }
    EXPECT_NEAR(out(0, 0), 1.0, 1e-12) << "healthy eigenvalue 1.0 must be unaffected by the floor";
}

// ── Eigensolve: eig_nonsymmetric ─────────────────────────────────────

// [Basics] Upper-triangular A=[[2,1],[0,3]] → real eigenvalues {2,3}, zero imag.
TEST(Eigensolve, EigNonsymmetricReturnsRealSpectrumOfTriangularMatrix)
{
    RealMatrix a = mat2(2.0, 1.0, 0.0, 3.0);
    RealVector wr;
    RealVector wi;
    linalg::eig_nonsymmetric(a, wr, wi);
    ASSERT_EQ(wr.size(), std::size_t(2));
    ASSERT_EQ(wi.size(), std::size_t(2));
    EXPECT_NEAR(std::min(wr(0), wr(1)), 2.0, 1e-12);
    EXPECT_NEAR(std::max(wr(0), wr(1)), 3.0, 1e-12);
    EXPECT_NEAR(wi(0), 0.0, 1e-12);
    EXPECT_NEAR(wi(1), 0.0, 1e-12);
}

// [Edge] Skew A=[[0,1],[-1,0]] → conjugate pair ±i (real parts 0, imag ±1).
TEST(Eigensolve, EigNonsymmetricReturnsConjugatePairOfSkewMatrix)
{
    RealMatrix a = mat2(0.0, 1.0, -1.0, 0.0);
    RealVector wr;
    RealVector wi;
    linalg::eig_nonsymmetric(a, wr, wi);
    ASSERT_EQ(wr.size(), std::size_t(2));
    ASSERT_EQ(wi.size(), std::size_t(2));
    EXPECT_NEAR(wr(0), 0.0, 1e-12);
    EXPECT_NEAR(wr(1), 0.0, 1e-12);
    EXPECT_NEAR(std::min(wi(0), wi(1)), -1.0, 1e-12);
    EXPECT_NEAR(std::max(wi(0), wi(1)), 1.0, 1e-12);
}

// [Basics] Right eigenvectors: for the real case A·v_j == λ_j·v_j per column.
TEST(Eigensolve, EigNonsymmetricRightEigenvectorsSatisfyEigenEquation)
{
    RealMatrix a = mat2(2.0, 1.0, 0.0, 3.0);
    RealVector wr;
    RealVector wi;
    RealMatrix vr;
    linalg::eig_nonsymmetric(a, wr, wi, &vr);
    ASSERT_EQ(vr.shape(0), std::size_t(2));
    ASSERT_EQ(vr.shape(1), std::size_t(2));
    for (std::size_t j = 0; j < 2; ++j)
    {
        ASSERT_NEAR(wi(j), 0.0, 1e-12) << "expected real eigenvalue at " << j;
        const double v0 = vr(0, j);
        const double v1 = vr(1, j);
        // A·v (row-major A literals) vs λ·v.
        const double av0 = 2.0 * v0 + 1.0 * v1;
        const double av1 = 0.0 * v0 + 3.0 * v1;
        EXPECT_NEAR(av0, wr(j) * v0, 1e-12) << "A·v != λ·v (row 0), col " << j;
        EXPECT_NEAR(av1, wr(j) * v1, 1e-12) << "A·v != λ·v (row 1), col " << j;
    }
}

// [Immutability] dgeev destroys its matrix argument; the wrapper must copy, so
// the caller's A is bitwise unchanged after the call.
TEST(Eigensolve, EigNonsymmetricLeavesInputUnchanged)
{
    RealMatrix a = mat2(2.0, 1.0, 0.0, 3.0);
    RealMatrix before = a;
    RealVector wr;
    RealVector wi;
    linalg::eig_nonsymmetric(a, wr, wi);
    for (std::size_t i = 0; i < 2; ++i)
    {
        for (std::size_t j = 0; j < 2; ++j)
            EXPECT_EQ(a(i, j), before(i, j)) << "A mutated at (" << i << "," << j << ")";
    }
}

// ── Eigensolve: natural_orbitals ─────────────────────────────────────

// [Contract] The occupations of P = 2 C Cᵀ in a non-orthogonal basis are
// exactly {0, 2, 2}, and the two most occupied natural orbitals rebuild P.
TEST(Eigensolve, NaturalOrbitalsRecoverClosedShellDensity)
{
    const RealMatrix S = overlap_3x3();
    RealMatrix C;
    const RealMatrix P = closed_shell_density(S, C);
    const RealMatrix X = linalg::build_orthogonalization_matrix(S);

    auto [occ, nat] = linalg::natural_orbitals(P, S, X);
    ASSERT_EQ(occ.size(), std::size_t(3));
    EXPECT_NEAR(occ(0), 0.0, 1e-12);
    EXPECT_NEAR(occ(1), 2.0, 1e-12);
    EXPECT_NEAR(occ(2), 2.0, 1e-12);

    const RealMatrix top = xt::view(nat, xt::all(), xt::range(1, 3));
    const RealMatrix P_rebuilt = 2.0 * xt::linalg::dot(top, xt::transpose(top));
    for (std::size_t i = 0; i < 3; ++i)
    {
        for (std::size_t j = 0; j < 3; ++j)
            EXPECT_NEAR(P_rebuilt(i, j), P(i, j), 1e-12) << "P mismatch at (" << i << "," << j << ")";
    }
}

// ── CanonicalOrth ────────────────────────────────────────────────────
//
// Fixtures are synthetic S = Q D Q^T with a hand-written orthogonal Q built
// from Pythagorean-triple Givens rotations, plus an exactly diagonal S for
// assertions where LAPACK dsyevd is bitwise exact.
//
// Tolerance calibration (numpy/LAPACK dsyevd on the exact fixture):
//  - kept-column residual max|X^T S X - I_3| ~ 7e-16  -> 1e-12 bound is safe.
//  - reconstructed 1e-12 eigenvalue carries Weyl noise |ds| <= eps*||S||
//    ~ 3e-16 absolute (~3e-4 relative!), so s_min on the *rotated* fixture is
//    pinned absolutely (1e-14); the relative 1e-6 pin lives on the *diagonal*
//    fixture where dsyevd reproduces the entry exactly.
//  - tau = 0 on the near-singular fixture scales the near-null column by
//    1/sqrt(1e-12) = 1e6, amplifying the eigh residual to ~5e-5 in X^T S X;
//    the tight 1e-12 identity bound for the keep-all case therefore uses a
//    well-conditioned D through the same Q.

// [ac-001] One ~1e-12 eigen-direction below tau=1e-8 is dropped: exactly one
// column goes and X is n x (n-1).
TEST(CanonicalOrth, ConstructorDropsSubThresholdDirection)
{
    CanonicalOrth r(make_near_singular_s(), kTau);
    ASSERT_EQ(r.X.shape(0), 4u);
    EXPECT_EQ(r.X.shape(1), 3u);
    EXPECT_EQ(r.n_dropped, 1);
}

// [ac-001] Domain validation: X^T S X = I_m — the Roothaan-Hall
// well-conditioning invariant that makes F' = X^T F X an ordinary
// symmetric eigenproblem on the kept subspace.
TEST(CanonicalOrth, ConstructorSOrthonormalizesKeptColumns)
{
    RealMatrix s = make_near_singular_s();
    CanonicalOrth r(s, kTau);
    ASSERT_EQ(r.X.shape(1), 3u);
    EXPECT_LT(max_abs_dev_from_identity(xt_s_x(s, r.X)), 1e-12) << "kept columns must S-orthonormalize the subspace";
}

// [ac-001] s_min reports the raw smallest eigenvalue of S (before
// filtering), although that direction is dropped. Rotated fixture: absolute
// pin, eigh carries Weyl noise |ds| <= eps * ||S||_2 ~ 3e-16 (measured), so
// 1e-14 gives ~30x margin while still proving s_min is the injected 1e-12
// direction and not 0.5. Exactly diagonal fixture: dsyevd reproduces the
// injected eigenvalue exactly, so s_min must match to relative 1e-6.
TEST(CanonicalOrth, ConstructorReportsRawSmallestEigenvalue)
{
    CanonicalOrth rotated(make_near_singular_s(), kTau);
    EXPECT_NEAR(rotated.s_min, kTinyEig, 1e-14) << "s_min must be the raw pre-filter smallest eigenvalue";
    CanonicalOrth diagonal(make_diagonal_s(), kTau);
    EXPECT_EQ(diagonal.n_dropped, 1);
    EXPECT_NEAR(diagonal.s_min, kTinyEig, 1e-6 * kTinyEig);
}

// tau = 0 disables filtering: all n columns are kept, even the direction the
// default threshold would drop, and on a well-conditioned S the full n x n X
// satisfies X^T S X = I_n to 1e-12. (The near-singular fixture cannot carry
// this tight bound: 1/sqrt(1e-12) amplifies the eigh residual to ~5e-5.)
TEST(CanonicalOrth, ConstructorKeepsEveryColumnForZeroTau)
{
    RealMatrix s = make_healthy_s();
    CanonicalOrth r(s, 0.0);
    ASSERT_EQ(r.X.shape(0), 4u);
    ASSERT_EQ(r.X.shape(1), 4u);
    EXPECT_EQ(r.n_dropped, 0);
    EXPECT_LT(max_abs_dev_from_identity(xt_s_x(s, r.X)), 1e-12);

    CanonicalOrth near_singular(make_near_singular_s(), 0.0);
    EXPECT_EQ(near_singular.X.shape(1), 4u);
    EXPECT_EQ(near_singular.n_dropped, 0);
}

// [ac-001] tau above the largest eigenvalue (1.5) drops every column ->
// std::runtime_error (repo "no fallback values" convention).
TEST(CanonicalOrth, ConstructorRejectsTauDroppingEveryColumn)
{
    RealMatrix s = make_near_singular_s();
    EXPECT_THROW(CanonicalOrth(s, 10.0), std::runtime_error);
}

// Keep rule is s_i >= tau, so tau exactly equal to an eigenvalue KEEPS that
// column. Diagonal fixture: dsyevd returns 0.5 exactly, so with tau = 0.5 the
// comparison is exact — only the 1e-12 direction is dropped. (A strict '>'
// bug would drop 2 columns and yield a 4x2 X.)
TEST(CanonicalOrth, ConstructorKeepsColumnWithEigenvalueEqualToTau)
{
    CanonicalOrth r(make_diagonal_s(), 0.5);
    EXPECT_EQ(r.X.shape(1), 3u);
    EXPECT_EQ(r.n_dropped, 1);
}

// Healthy basis: the lowdin member must be BITWISE identical to
// build_orthogonalization_matrix(S) — same eigendecomposition, same
// operations — so the SCF loop can pay one eigh per run() instead of two
// without moving any pre-existing result.
TEST(CanonicalOrth, ConstructorCachesLowdinBitwiseEqualToOrthogonalizationMatrix)
{
    RealMatrix s = make_healthy_s();
    CanonicalOrth r(s, kTau);
    ASSERT_EQ(r.n_dropped, 0);
    RealMatrix legacy = ATV::cpu::linalg::build_orthogonalization_matrix(s);
    ASSERT_EQ(r.lowdin.shape(0), 4u);
    ASSERT_EQ(r.lowdin.shape(1), 4u);
    for (std::size_t i = 0; i < 4; ++i)
    {
        for (std::size_t j = 0; j < 4; ++j)
        {
            EXPECT_EQ(r.lowdin(i, j), legacy(i, j))
                << "lowdin differs from build_orthogonalization_matrix at (" << i << "," << j << ")";
        }
    }
}

// Filtered basis: no meaningful full-rank S^{-1/2} — lowdin stays empty.
TEST(CanonicalOrth, ConstructorLeavesLowdinEmptyWhenColumnsDropped)
{
    CanonicalOrth r(make_near_singular_s(), kTau);
    ASSERT_EQ(r.n_dropped, 1);
    EXPECT_EQ(r.lowdin.size(), 0u);
}

// Immutability: the input overlap matrix is read-only — bitwise unchanged
// after the call (the eigensolver must work on a copy, not in place).
TEST(CanonicalOrth, ConstructorLeavesOverlapUnchanged)
{
    RealMatrix s = make_near_singular_s();
    RealMatrix before = s;
    (void)CanonicalOrth(s, kTau);
    for (std::size_t i = 0; i < 4; ++i)
    {
        for (std::size_t j = 0; j < 4; ++j)
            EXPECT_EQ(s(i, j), before(i, j)) << "S mutated at (" << i << "," << j << ")";
    }
}
