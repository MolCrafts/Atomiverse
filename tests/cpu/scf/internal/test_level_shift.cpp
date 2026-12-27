/// @file tests/cpu/scf/internal/test_level_shift.cpp
/// @brief Unit tests of free function `internal::apply_level_shift`
///        (cpu/scf/internal/level_shift.h), the Saunders–Hillier level shift,
///        on a synthetic generalized eigenproblem. No SCF.

#include <cmath>

#include <gtest/gtest.h>

#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/scf/internal/level_shift.h"

using namespace ATV::cpu::scf;

// ── Level shift (internal::apply_level_shift) ────────────────────────
// hf-robust-03 ac-002: spectral contract of the Saunders–Hillier shift.
// Synthetic generalized-eigenproblem fixture: pick SPD S and target
// eigenvalues ε, build C = L^{-T} Q (so CᵀSC = I) and F = S C diag(ε) Cᵀ S;
// then F C = S C ε holds by construction and the fixture is self-checking.

namespace {

struct LevelShiftFixture {
    RealMatrix F;
    RealMatrix S;
    RealMatrix D_occ; ///< C_occ C_occᵀ over the lowest n_occ orbitals.
    xt::xtensor<double, 1> eps;
    int n_occ;
};

LevelShiftFixture make_level_shift_fixture() {
    LevelShiftFixture fx;
    fx.S = {{1.0, 0.2, 0.0}, {0.2, 1.1, 0.1}, {0.0, 0.1, 0.9}};
    fx.eps = {-1.0, 0.3, 0.8};
    fx.n_occ = 1;

    // C = L^{-T} Q with S = L Lᵀ and a fixed orthogonal Q (3-4-5 Givens).
    RealMatrix L = xt::linalg::cholesky(fx.S);
    RealMatrix Q = {{0.8, 0.6, 0.0}, {-0.6, 0.8, 0.0}, {0.0, 0.0, 1.0}};
    RealMatrix Linv_t(xt::linalg::inv(xt::transpose(L)));
    RealMatrix C(xt::linalg::dot(Linv_t, Q));

    RealMatrix E = xt::zeros<double>({3, 3});
    for (int i = 0; i < 3; ++i)
        E(i, i) = fx.eps(i);
    RealMatrix SC(xt::linalg::dot(fx.S, C));
    RealMatrix SCE(xt::linalg::dot(SC, E));
    fx.F = xt::linalg::dot(SCE, xt::transpose(SC));

    auto C_occ = xt::view(C, xt::all(), xt::range(0, fx.n_occ));
    fx.D_occ = xt::linalg::dot(C_occ, xt::transpose(C_occ));
    return fx;
}

} // namespace

// Virtual eigenvalues shift by exactly λ; occupied ones are unchanged
// (tol 1e-12; generalized eigensolve verification).
TEST(LevelShift, ApplyLevelShiftMovesVirtualsByLambdaAndKeepsOccupied) {
    auto fx = make_level_shift_fixture();

    // Fixture self-check: unshifted spectrum reproduces ε.
    auto [eig0, C0] =
        ATV::cpu::linalg::diagonalize_fock_generalized(fx.F, fx.S);
    for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(eig0(i), fx.eps(i), 1e-12);

    const double lambda = 0.37;
    RealMatrix F_shift = ATV::cpu::scf::internal::apply_level_shift(
        fx.F, fx.S, fx.D_occ, lambda);
    auto [eig1, C1] =
        ATV::cpu::linalg::diagonalize_fock_generalized(F_shift, fx.S);

    EXPECT_NEAR(eig1(0), fx.eps(0), 1e-12) << "occupied ε must not move";
    EXPECT_NEAR(eig1(1), fx.eps(1) + lambda, 1e-12) << "virtual ε + λ";
    EXPECT_NEAR(eig1(2), fx.eps(2) + lambda, 1e-12) << "virtual ε + λ";
}

// |λ| <= 1e-4 is a strict element-wise no-op (PySCF skip rule).
TEST(LevelShift, ApplyLevelShiftIsElementwiseIdentityAtSkipThreshold) {
    auto fx = make_level_shift_fixture();
    RealMatrix F_out =
        ATV::cpu::scf::internal::apply_level_shift(fx.F, fx.S, fx.D_occ, 1e-4);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            EXPECT_EQ(F_out(i, j), fx.F(i, j));
}

TEST(LevelShift, ApplyLevelShiftReusesCallerStorage) {
    auto fx = make_level_shift_fixture();
    auto product = RealMatrix::from_shape(fx.S.shape());
    auto out = RealMatrix::from_shape(fx.S.shape());
    const auto* buffer = out.data();
    const auto* scratch = product.data();
    for (double shift : {0.5, 2.0}) {
        internal::apply_level_shift(fx.F, fx.S, fx.D_occ, shift, false,
                                    &product, out);
        EXPECT_EQ(buffer, out.data());
        EXPECT_EQ(scratch, product.data());
    }
}

TEST(LevelShift, ApplyLevelShiftRejectsAliasedOutput) {
    auto fx = make_level_shift_fixture();
    RealMatrix product;
    for (auto* out : {&fx.F, &fx.S, &fx.D_occ, &product})
        EXPECT_THROW(internal::apply_level_shift(fx.F, fx.S, fx.D_occ, 0.5,
                                                 false, &product, *out),
                     std::invalid_argument);
}
