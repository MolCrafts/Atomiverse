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
