#include "atomiverse/core/dispersion/internal/ts.h"
#include <gtest/gtest.h>
using namespace ATV::dispersion::internal;
TEST(TsAtom, ScaledUsesDifferentVolumePowers) {
    TsAtom atom{2, 3, 4};
    auto scaled = atom.scaled(8);
    EXPECT_DOUBLE_EQ(scaled.alpha, 16);
    EXPECT_DOUBLE_EQ(scaled.c6, 192);
    EXPECT_DOUBLE_EQ(scaled.radius, 8);
}
TEST(TsAtom, CombineCommutesWithVolumeScaling) {
    TsAtom a{4.5, 6.5, 3.1}, b{5.4, 15.6, 3.19};
    EXPECT_NEAR(a.scaled(.4).combine(b.scaled(.7)), .28 * a.combine(b), 1e-14);
}
TEST(TsPair, EvaluateMatchesDistanceAndVolumeDerivatives) {
    TsPair pair{9, .94, 20};
    auto term = [&](double r, double a, double b) {
        return pair.evaluate(r, a, b, 3.1 * std::cbrt(a), 3.19 * std::cbrt(b));
    };
    double r = 4.6, a = .7, b = .3, h = 1e-5;
    auto t = term(r, a, b);
    EXPECT_LT(t.energy, 0);
    EXPECT_NEAR(t.dr,
                (term(r + h, a, b).energy - term(r - h, a, b).energy) / (2 * h),
                1e-11);
    EXPECT_NEAR(t.dva,
                (term(r, a + h, b).energy - term(r, a - h, b).energy) / (2 * h),
                1e-11);
    EXPECT_NEAR(t.dvb,
                (term(r, a, b + h).energy - term(r, a, b - h).energy) / (2 * h),
                1e-11);
}
