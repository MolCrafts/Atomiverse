#include "atomiverse/cpu/scf/internal/mp2_gradient.h"

#include <gtest/gtest.h>

using namespace ATV::cpu::scf;

TEST(Mp2Gradient, Mp2PairDensityMatchesDirectSpinContraction)
{
    const RealMatrix Co = {{.7, .1}, {-.3, .4}, {.2, .5}, {.6, -.1}, {.3, .2}};
    const RealMatrix Cv = {{.3, .4, .5}, {.6, .2, -.1}, {.3, -.2, .1}, {.2, .8, .4}, {.7, .6, .2}};
    xt::xtensor<double, 4> t = xt::empty<double>({2, 2, 3, 3});
    for (int k = 0; k < 36; ++k)
        t.data()[k] = (k * k % 17 - 8) * 0.01;
    const auto gamma = internal::mp2_pair_density(t, Co, Cv);
    for (int p = 0; p < 5; ++p)
    {
        for (int q = 0; q < 5; ++q)
        {
            for (int r = 0; r < 5; ++r)
            {
                for (int s = 0; s < 5; ++s)
                {
                    double expected = 0;
                    for (int i = 0; i < 2; ++i)
                    {
                        for (int j = 0; j < 2; ++j)
                        {
                            for (int a = 0; a < 3; ++a)
                            {
                                for (int b = 0; b < 3; ++b)
                                {
                                    expected += (2 * t(i, j, a, b) - t(i, j, b, a)) *
                                                (Co(p, i) * Cv(q, a) + Co(q, i) * Cv(p, a)) *
                                                (Co(s, j) * Cv(r, b) + Co(r, j) * Cv(s, b));
                                }
                            }
                        }
                    }
                    EXPECT_NEAR(gamma(p, q, r, s), expected, 1e-14);
                }
            }
        }
    }
}

TEST(Mp2Gradient, Ump2PairDensityMatchesUnequalSpinContraction)
{
    const RealMatrix oa = {{.7, .1}, {-.3, .4}, {.2, .5}, {.6, -.1}};
    const RealMatrix va = {{.3, .4}, {.6, .2}, {.3, -.2}, {.2, .8}};
    const RealMatrix ob = {{.2}, {.6}, {-.3}, {.7}};
    const RealMatrix vb = {{.1, .4, .5}, {.6, .8, -.1}, {.3, -.2, .1}, {.2, .8, .4}};
    xt::xtensor<double, 4> t = xt::empty<double>({2, 1, 2, 3});
    for (int k = 0; k < 12; ++k)
        t.data()[k] = (k - 5) * .01;
    const auto gamma = internal::ump2_pair_density(t, oa, va, ob, vb);
    // Direct AO expansion of (1 + P_pq)(1 + P_rs) T_ab / 2.
    for (int p = 0; p < 4; ++p)
    {
        for (int q = 0; q < 4; ++q)
        {
            for (int r = 0; r < 4; ++r)
            {
                for (int s = 0; s < 4; ++s)
                {
                    double expected = 0;
                    for (int i = 0; i < 2; ++i)
                    {
                        for (int a = 0; a < 2; ++a)
                        {
                            for (int b = 0; b < 3; ++b)
                            {
                                expected += .5 * t(i, 0, a, b) * (oa(p, i) * va(q, a) + oa(q, i) * va(p, a)) *
                                            (ob(r, 0) * vb(s, b) + ob(s, 0) * vb(r, b));
                            }
                        }
                    }
                    EXPECT_NEAR(gamma(p, q, r, s), expected, 1e-14);
                }
            }
        }
    }
}

TEST(Mp2Gradient, Ump2OrbitalResponseKeepsSignedCurvatureAndMinimizesNorm)
{
    // 2x = 6, -4y = 8. The minimum-norm solution sets the free z to zero.
    const RealMatrix h = {{2., 0., 0.}, {0., -4., 0.}, {0., 0., 0.}};
    const auto z = internal::ump2_orbital_response(h, {6., 8., 0.});
    EXPECT_DOUBLE_EQ(z(0), 3.);
    EXPECT_DOUBLE_EQ(z(1), -2.);
    EXPECT_DOUBLE_EQ(z(2), 0.);
}

TEST(Mp2Gradient, Ump2OrbitalResponseRejectsGradientAlongFreeRotation)
{
    const RealMatrix h = {{2., 0., 0.}, {0., -4., 0.}, {0., 0., 0.}};
    EXPECT_THROW(internal::ump2_orbital_response(h, {6., 8., 1.}), std::runtime_error);
}
