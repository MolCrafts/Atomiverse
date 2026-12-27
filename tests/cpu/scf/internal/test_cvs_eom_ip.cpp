#include "atomiverse/cpu/scf/internal/cvs_eom_ip.h"
#include <gtest/gtest.h>
namespace ATV::cpu::scf::internal {
class CvsEomIpTest : public testing::Test {
  protected:
    xt::xtensor<double, 4> eri = xt::zeros<double>({3, 3, 3, 3});
    xt::xtensor<double, 2> s = xt::zeros<double>({2, 1});
    xt::xtensor<double, 4> t = xt::zeros<double>({2, 2, 1, 1});
    xt::xtensor<double, 1> eps = {-3., -1., 2.};
};
TEST_F(CvsEomIpTest, ApplyRetainsBothMixedOrdersAndRepeatedCore) {
    CvsEomIp op(eri, s, t, eps, 1);
    EXPECT_EQ(op.apply({1, 2, 3, 4}), (std::vector<double>{3, 16, 18, 24}));
    EXPECT_THROW(op.apply({1, 2, 3, 4, 5}), std::invalid_argument);
}
TEST_F(CvsEomIpTest, SolvePreservesSpatialMultiplicity) {
    auto result = CvsEomIp(eri, s, t, eps, 2).solve(6);
    EXPECT_EQ(result.energy_ev.size(), 6u);
    EXPECT_EQ(result.energy_ev[3], result.energy_ev[4]);
    EXPECT_EQ(result.residual_norm_ha[3], 0);
}
} // namespace ATV::cpu::scf::internal
