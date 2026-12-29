#include "atomiverse/cpu/scf/eom_ea_ccsd.h"
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include <gtest/gtest.h>

namespace ATV::cpu::scf::internal
{
namespace
{
using Vector = std::vector<double>;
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
