#include "atomiverse/cpu/scf/eom_ea_ccsd.h"
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include <gtest/gtest.h>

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
    // The exact eigenvalue 2 cannot replace the unresolved lower pair ±i.
    EXPECT_THROW(
        charged_davidson<EOMEACCSDResult>({0, 0, 2}, 1, [](const Vector& x) { return Vector{-x[1], x[0], 2 * x[2]}; }),
        std::runtime_error);
}
} // namespace
} // namespace ATV::cpu::scf::internal
