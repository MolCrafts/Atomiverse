#include "atomiverse/cpu/scf/internal/spin_orbital_integrals.h"
#include "atomiverse/cpu/scf/internal/uadc3.h"
#include <gtest/gtest.h>
#include <numeric>

namespace
{
using ATV::cpu::scf::internal::NeutralADC3;
using ATV::cpu::scf::internal::SpinOrbitalIntegrals;
const xt::xtensor<double, 2> identity = {{1., 0.}, {0., 1.}};

TEST(NeutralADC3, ConstructorRejectsDegenerateGap)
{
    const SpinOrbitalIntegrals eri(xt::zeros<double>({2, 2, 2, 2}), identity, identity, 1, 1);
    EXPECT_THROW(NeutralADC3(eri, {-1., -1., -1., 1.}, 2), std::invalid_argument);
}

TEST(NeutralADC3, ApplyKeepsSingleWithoutDoubles)
{
    // One electron, no interaction. Only the alpha gap survives.
    const SpinOrbitalIntegrals eri(xt::zeros<double>({2, 2, 2, 2}), identity, identity, 1, 0);
    const NeutralADC3 op(eri, {-1., 1., -1., 1.}, 1);
    EXPECT_EQ(op.apply({-3.}), NeutralADC3::Vector{-6.});
}

TEST(NeutralADC3, ApplyContractsIndependentMixedPair)
{
    // Two electrons in two orbitals, gaps 2. Only (01|01)=g and
    // (01|11)=v and permutations. Slater-Condon gives Wss=g for all
    // entries, Wdd=2g, B1=v. With t=g/4 in hole-first order the ground
    // shift is -g*t*(1-g/2), t1=-v*t/2 and B2=v*t.
    xt::xtensor<double, 4> ao = xt::zeros<double>({2, 2, 2, 2});
    constexpr double g = .2;
    constexpr double v = .3;
    constexpr double t = g / 4;
    for (int i : {0, 1})
    {
        for (int j : {0, 1})
        {
            ao(i, 1 - i, j, 1 - j) = g;
        }
        ao(i, 1 - i, 1, 1) = ao(1, 1, i, 1 - i) = v;
    }
    const SpinOrbitalIntegrals eri(ao, identity, identity, 1, 1);
    const NeutralADC3 op(eri, {-1., -1., 1., 1.}, 2);
    const auto s = op.apply({1., 0., 0.});
    const auto d = op.apply({0., 0., 1.});
    EXPECT_NEAR(s[0], 2 + g + g * t * (1 - g / 2) + v * v * t, 1e-13);
    EXPECT_NEAR(s[1], g + v * v * t, 1e-13);
    EXPECT_NEAR(s[2], v * (1 + t), 1e-13);
    EXPECT_NEAR(d[0], s[2], 1e-13);
    EXPECT_NEAR(d[2], 4 + 2 * g, 1e-13);
}

TEST(NeutralADC3, ApplyIsHermitianWithUnequalSpinSpaces)
{
    const xt::xtensor<double, 2> c = xt::eye<double>(4);
    xt::xtensor<double, 4> ao = xt::zeros<double>({4, 4, 4, 4});
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            for (int k = 0; k < 4; ++k)
            {
                for (int l = 0; l < 4; ++l)
                {
                    ao(i, j, k, l) = 1. / (2 + i * j + k * l + i + j + k + l);
                }
            }
        }
    }
    const SpinOrbitalIntegrals eri(ao, c, c, 2, 1);
    const NeutralADC3 op(eri, {-2., -1., -2., 1., 2., .5, 1., 2.}, 3);
    // 4+3 singles, one like-spin and 2*2*3 mixed doubles.
    ASSERT_EQ(op.diagonal().size(), 20U);
    NeutralADC3::Vector x(20);
    NeutralADC3::Vector y(20);
    std::iota(x.begin(), x.end(), -7.);
    std::iota(y.rbegin(), y.rend(), -11.);
    const auto ax = op.apply(x);
    const auto ay = op.apply(y);
    EXPECT_NEAR(std::inner_product(x.begin(), x.end(), ay.begin(), 0.),
                std::inner_product(y.begin(), y.end(), ax.begin(), 0.), 1e-11);
}
} // namespace
