#include "atomiverse/cpu/scf/internal/cvs_eom_ip.h"
#include <gtest/gtest.h>
namespace ATV::cpu::scf::internal
{
namespace
{
using Operator = CvsEomIp;
class CvsEomIp : public testing::Test
{
  protected:
    xt::xtensor<double, 4> eri = xt::zeros<double>({3, 3, 3, 3});
    xt::xtensor<double, 2> s = xt::zeros<double>({2, 1});
    xt::xtensor<double, 4> t = xt::zeros<double>({2, 2, 1, 1});
    xt::xtensor<double, 1> eps = {-3., -1., 2.};
};
TEST_F(CvsEomIp, ApplyRetainsBothMixedOrdersAndRepeatedCore)
{
    Operator op(eri, s, t, eps, 1);
    EXPECT_EQ(op.apply({1, 2, 3, 4}), (std::vector<double>{3, 16, 18, 24}));
}
TEST_F(CvsEomIp, ApplyRejectsValenceOnlyCoordinate)
{
    Operator op(eri, s, t, eps, 1);
    EXPECT_THROW(static_cast<void>(op.apply({1, 2, 3, 4, 5})), std::invalid_argument);
}
TEST_F(CvsEomIp, SolvePreservesSpatialMultiplicity)
{
    auto result = Operator(eri, s, t, eps, 2).solve(6);
    EXPECT_EQ(result.energy_ev.size(), 6u);
    EXPECT_EQ(result.energy_ev[3], result.energy_ev[4]);
    EXPECT_EQ(result.residual_norm_ha[3], 0);
}
TEST_F(CvsEomIp, ApplyActsWithRightVirtualBlock)
{
    // Only Lvv[1,0] couples this repeated-core input to the other virtual.
    eri = xt::zeros<double>({4, 4, 4, 4});
    s = xt::zeros<double>({2, 2});
    t = xt::zeros<double>({2, 2, 2, 2});
    eps = {-3., -1., 2., 4.};
    s(1, 0) = 1;
    eri(1, 2, 3, 2) = 1;
    Operator op(eri, s, t, eps, 1);
    EXPECT_EQ(op.apply({0, 1, 0, 0, 0, 0, 0})[4], 1);
    EXPECT_EQ(op.apply({0, 0, 0, 0, 1, 0, 0})[1], 0);
}
TEST_F(CvsEomIp, ConstructorRejectsInvalidCoreBoundary)
{
    EXPECT_THROW(Operator(eri, s, t, eps, 3), std::invalid_argument);
    eps(1) = eps(0);
    EXPECT_THROW(Operator(eri, s, t, eps, 1), std::invalid_argument);
}
TEST_F(CvsEomIp, SolveRejectsInsufficientRealRoots)
{
    // A skew pair in Woooo gives conjugate eigenvalues in the mixed sector.
    eri(0, 1, 1, 0) = 1;
    eri(1, 0, 0, 1) = -1;
    Operator op(eri, s, t, eps, 1);
    EXPECT_THROW(static_cast<void>(op.solve(4)), std::runtime_error);
}
} // namespace
} // namespace ATV::cpu::scf::internal
