#include "atomiverse/cpu/scf/internal/eom_ee_singlet.h"
#include <gtest/gtest.h>

namespace ATV::cpu::scf::internal
{
namespace
{
using Operator = EomEeSinglet;
class EomEeSinglet : public testing::Test
{
  protected:
    xt::xtensor<double, 4> eri = xt::zeros<double>({4, 4, 4, 4});
    xt::xtensor<double, 2> s = xt::zeros<double>({2, 2});
    xt::xtensor<double, 4> t = xt::zeros<double>({2, 2, 2, 2});
    xt::xtensor<double, 1> eps = {-1., -.7, .3, .8};
};

TEST_F(EomEeSinglet, ApplyPacksOrbitalGapsInPairTriangleOrder)
{
    // Independent particles: each promotion adds eps_a - eps_i.
    const auto sigma = Operator(eri, s, t, eps).apply(std::vector<double>(14, 1.));
    const std::vector<double> gaps{1.3, 1.8, 1., 1.5, 2.6, 3.1, 3.6, 2.3, 2.8, 2., 2.8, 3.3, 2.5, 3.};
    ASSERT_EQ(sigma.size(), gaps.size());
    for (size_t k = 0; k < gaps.size(); ++k)
        EXPECT_NEAR(sigma[k], gaps[k], 1e-14);
}

TEST_F(EomEeSinglet, ApplyCouplesSinglesAndPairSymmetricDoubles)
{
    // PySCF 2.15.1 EOMEESinglet.matvec, identity MOs, diagonal Fock eps,
    // two occupied orbitals, ERIs below, vector_to_amplitudes(arange(1,15)/100).
    auto pair = [](int i, int j) {
        const int m = std::max(i, j);
        return m * (m + 1) / 2 + std::min(i, j);
    };
    for (int i = 0; i < 4; ++i)
    {
        s.data()[i] = (i + 1) / 100.;
        for (int j = 0; j < 4; ++j)
        {
            t(i / 2, j / 2, i % 2, j % 2) = (5 + pair(i, j)) / 100.;
            for (int k = 0; k < 4; ++k)
            {
                for (int l = 0; l < 4; ++l)
                    eri(i, j, k, l) = ((pair(pair(i, j), pair(k, l)) * 17 + 2) % 31 - 15) / 200.;
            }
        }
    }
    Operator op(eri, s, t, eps);
    auto check = [&](const std::vector<double>& x, const std::vector<double>& expected) {
        const auto sigma = op.apply(x);
        ASSERT_EQ(sigma.size(), expected.size());
        for (size_t k = 0; k < sigma.size(); ++k)
            EXPECT_NEAR(sigma[k], expected[k], 1e-12) << k;
    };
    std::vector<double> x(14);
    for (int i = 0; i < 14; ++i)
        x[i] = (i + 1) / 10.;
    check(x, {-.15255995, .3426258, .06086795, .3577652, .667979112, 1.541526528, 2.572621682, 1.355752694, 2.281490344,
              1.592679584, 2.343632818, 3.587720162, 2.770527464, 3.496421218});
    x.assign(14, 0.);
    x[8] = 1.;
    check(x, {-.00255, .16275, -.0266, .00965, .157764, -.1490205, .21343, -.2295065, 2.969582, .191513, -.0232225,
              -.121229, .0133165, .122112});
}

TEST_F(EomEeSinglet, ApplyAddsBothLaddersToEachOccupiedPair)
{
    // Three occupied orbitals, one virtual. With only (ii|jj) and (33|33)
    // nonzero, each double has coefficient 4 + (ii|jj) + (33|33).
    s = xt::zeros<double>({3, 1});
    t = xt::zeros<double>({3, 3, 1, 1});
    eps = {-1., -1., -1., 1.};
    eri(2, 2, 0, 0) = eri(0, 0, 2, 2) = 2.;
    eri(2, 2, 1, 1) = eri(1, 1, 2, 2) = 3.;
    eri(3, 3, 3, 3) = 1.;
    const auto sigma = Operator(eri, s, t, eps).apply({0., 0., 0., 1., 2., 3., 4., 5., 6.});
    EXPECT_EQ(sigma, (std::vector<double>{0., 0., 0., 5., 10., 15., 28., 40., 30.}));
}

TEST_F(EomEeSinglet, DimensionRejectsEmptyAndOversizedSpaces)
{
    EXPECT_THROW(Operator::dimension(1, 0), std::invalid_argument);
    EXPECT_THROW(Operator::dimension(256, 256), std::invalid_argument);
}
} // namespace
} // namespace ATV::cpu::scf::internal
