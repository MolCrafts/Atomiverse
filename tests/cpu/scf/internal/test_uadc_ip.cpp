#include "atomiverse/cpu/scf/internal/uadc_ip.h"
#include <cmath>
#include <gtest/gtest.h>

namespace ATV::cpu::scf::internal
{
TEST(UadcIp, DoublesCountsOnlyPairsWithACoreHole)
{
    // Three alpha and two beta holes, one core each. Alpha removal
    // has two unordered alpha pairs and 3*2 - 2*1 mixed pairs.
    EXPECT_EQ(UadcIp::doubles(3, 1, 3, 1, 2, true), 4);
    EXPECT_EQ(UadcIp::doubles(3, 1, 2, 1, 3, false), 12);
    EXPECT_EQ(UadcIp::doubles(3, 3, 3, 3, 2, true), 6);
    EXPECT_EQ(UadcIp::doubles(2, 2, 3, 3, 2, false), 12);
    EXPECT_THROW(UadcIp::doubles(50000, 50000, 50000, 50000, 2, false), std::overflow_error);
}

TEST(UadcIp, ReducedKeepsBothMixedOrientationsAndSignedExchange)
{
    const UadcIp::Vector eps = {-4., -1., 2.};
    UadcIp::Tensor g = xt::zeros<double>({2, 1, 2, 1});
    g(0, 0, 1, 0) = 3.;
    g(1, 0, 0, 0) = 7.;
    g(1, 0, 1, 0) = 9.;
    UadcIp sector({{5.}}, 4);
    sector.append(g, eps, eps, 1, true);
    sector.append(g, eps, eps, 1, false);
    UadcIp::Matrix scaled = xt::empty<double>({4, 1});
    const auto h = sector.reduced(11., 0., scaled);
    ASSERT_EQ(h.shape(0), 5u);
    // Same-spin pair gives -(3-7). Mixed pairs (0,0), (1,0), (0,1)
    // contribute direct terms only. Valence-valence (1,1) is absent.
    EXPECT_EQ(h(0, 1), 4.);
    EXPECT_EQ(h(0, 2), 0.);
    EXPECT_EQ(h(0, 3), -7.);
    EXPECT_EQ(h(0, 4), -3.);
    EXPECT_EQ(h(2, 2), 10.);
    for (int r : {1, 3, 4})
    {
        EXPECT_EQ(h(r, r), 7.);
        EXPECT_EQ(h(r, 0), h(0, r));
    }
}

TEST(UadcIp, SolveIncludesUncoupledRepeatedPoles)
{
    // D = 3,3,5,6,7,8. Coupling only to 5 gives the two roots
    // 3 +/- sqrt(5) of the block with diagonals 1 and 5.
    const UadcIp::Vector eps = {-1., 1., 1., 3., 4., 5., 6.};
    UadcIp::Tensor g = xt::zeros<double>({1, 6, 1, 1});
    g(0, 2, 0, 0) = 1.;
    UadcIp sector({{1.}}, 6);
    sector.append(g, eps, eps, 1, false);
    const auto roots = sector.solve(3);
    EXPECT_NEAR(roots.at(0), 3. - std::sqrt(5.), 1e-10);
    EXPECT_NEAR(roots.at(1), 3., 1e-10);
    EXPECT_NEAR(roots.at(2), 3., 1e-10);
    EXPECT_NEAR(sector.solve(7).at(3), 3. + std::sqrt(5.), 1e-12);
    EXPECT_THROW((void)sector.solve(8), std::invalid_argument);
}
} // namespace ATV::cpu::scf::internal
