#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/eom_ea_ccsd.h"
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numeric>

namespace ATV::cpu::scf::internal
{
namespace
{
using Vector = std::vector<double>;
TEST(DavidsonBasis, RestartOrthonormalizesAndRotatesCachedImages)
{
    int calls = 0;
    auto action = [&](const Vector& x) {
        ++calls;
        return Vector{x[0] + x[1], 2 * x[1], 3 * x[2]};
    };
    DavidsonBasis basis(action);
    basis.append({1, 0, 0});
    basis.append({0, 1, 0});
    basis.append({0, 0, 1});
    linalg::RealMatrix store = xt::zeros<double>({3, 3});
    basis.project(store);
    // Keep e2 and e2 + e1, in that order. Gram-Schmidt gives e2, e1,
    // so V^T J V is the leading block with rows and columns exchanged.
    const linalg::RealMatrix right = {{1., 0., 0.}, {1., 1., 0.}, {0., 0., 1.}};
    basis.restart(right, {1, 0, 2}, 2);
    EXPECT_EQ(calls, 3);
    ASSERT_EQ(basis.size(), 2);
    const auto reduced = basis.project(store);
    EXPECT_DOUBLE_EQ(reduced(0, 0), 2);
    EXPECT_DOUBLE_EQ(reduced(0, 1), 0);
    EXPECT_DOUBLE_EQ(reduced(1, 0), 1);
    EXPECT_DOUBLE_EQ(reduced(1, 1), 1);
}

TEST(DavidsonBasis, RestartOrthonormalRotatesCachedImages)
{
    int calls = 0;
    auto action = [&](const Vector& x) {
        ++calls;
        return Vector{2 * x[0], 7 * x[1]};
    };
    DavidsonBasis basis(action);
    basis.append({1, 0});
    basis.append({0, 1});
    linalg::RealMatrix store = xt::zeros<double>({2, 2});
    EXPECT_EQ(basis.project(store)(0, 0), 2);
    // q = (3,4)/5 gives q^T diag(2,7) q = 130/25.
    basis.restart_orthonormal({{0.6, -0.8}, {0.8, 0.6}}, 1);
    EXPECT_EQ(calls, 2);
    ASSERT_EQ(basis.size(), 1);
    EXPECT_DOUBLE_EQ(basis.project(store)(0, 0), 5.2);
}

TEST(ChargedDavidson, ChargedDavidsonFindsLowerDisconnectedSatellite)
{
    // The coordinate seeds are exact eigenvectors. The omitted block
    // [[5, 6], [6, 6]] has characteristic polynomial x^2 - 11x - 6.
    Vector diagonal(49);
    std::iota(diagonal.begin(), diagonal.end(), 1.);
    const auto apply = [&](const Vector& x) {
        Vector y(x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            y[i] = diagonal[i] * x[i];
        y[4] += 6 * x[5];
        y[5] += 6 * x[4];
        return y;
    };
    const auto result = charged_davidson<UIPADC3Result, true>(diagonal, 1, apply, 1);
    ASSERT_EQ(result.energy_ev.size(), 1u);
    EXPECT_NEAR(result.energy_ev.front() / units::kHartreeInEv, (11 - std::sqrt(145.)) / 2, 1e-12);
    ASSERT_EQ(result.residual_norm_ha.size(), 1u);
    EXPECT_LE(result.residual_norm_ha.front(), 1e-9);
}
TEST(ChargedDavidson, ChargedDavidsonPreservesSignedDegenerateRoots)
{
    auto result = charged_davidson<EOMEACCSDResult>({2, -1, -1}, 3,
                                                    [](const Vector& x) { return Vector{2 * x[0], -x[1], -x[2]}; });
    EXPECT_EQ(result.energy_ev, (Vector{-units::kHartreeInEv, -units::kHartreeInEv, 2 * units::kHartreeInEv}));
    EXPECT_EQ(result.residual_norm_ha, Vector(3));
}
TEST(ChargedDavidson, ChargedDavidsonRejectsInvalidRootCounts)
{
    for (int roots : {-1, 0, 3})
    {
        EXPECT_THROW(charged_davidson<EOMEACCSDResult>({1, 1}, roots, [](const Vector& x) { return x; }),
                     std::invalid_argument);
    }
}
TEST(ChargedDavidson, ChargedDavidsonRejectsComplexPair)
{
    EXPECT_THROW(charged_davidson<EOMEACCSDResult>({0, 0}, 1, [](const Vector& x) { return Vector{-x[1], x[0]}; }),
                 std::runtime_error);
}
} // namespace
} // namespace ATV::cpu::scf::internal
