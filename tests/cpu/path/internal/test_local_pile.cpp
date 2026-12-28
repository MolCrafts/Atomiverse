#include "atomiverse/cpu/path/internal/local_pile.h"

#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

using ATV::cpu::path::internal::LocalPile;

TEST(LocalPile, ConstructorMatchesFiniteBeadPins)
{
    // pile.jsonl, columns A, B and V' for V=1.25 and xi=-0.35.
    const auto check = [](const LocalPile& pile, double variance, int j, double a, double b, double v) {
        const auto mode = pile.modes()[j];
        EXPECT_NEAR(mode.damping, a, 1e-12 * a);
        EXPECT_NEAR(mode.noise, b, 1e-12 * b);
        EXPECT_NEAR(mode.apply(1.25, -0.35), v, 1e-12 * std::abs(v));
        EXPECT_NEAR(mode.damping * mode.damping * variance + mode.noise * mode.noise, variance, 1e-12 * variance);
    };
    const LocalPile free(2, 3, 1, .75, 44.41321980490211, .007, .04, 1);
    check(free, .75, 0, .9162188716508776, .3469974559317323, 1.0238244799874907);
    check(free, .75, 1, .910919689799122, .35730797507500944, 1.013591820972649);
    const LocalPile odd(3, 3, 2, 1.5, 532.9586376588254, .003, .04, 1);
    for (int j : {1, 2})
        check(odd, 1.5 / 2, j, .9186748739516929, .3420926146197559, 1.0286111773227016);
    const LocalPile metal(4, 3, 4 * .00010364269656262175, 300 * 8.617333262145179e-5, 2.5580877570403535, .0004, .002,
                          1);
    const double metal_variance = 300 * 8.617333262145179e-5 / (4 * .00010364269656262175);
    check(metal, metal_variance, 0, .9048374180359595, 3.362093518948323, -.0456859590869636);
    for (int j : {1, 3})
        check(metal, metal_variance, j, .9565369727851092, 2.3027762398039195, .38969953205001473);
    check(metal, metal_variance, 2, .9390920612489816, 2.71383781420695, .22402184158879457);
}

TEST(LocalPile, ConstructorRejectsInvalidParameters)
{
    EXPECT_THROW(LocalPile(1, 3, 1, 1, 1, 1, 1, 1), std::invalid_argument);
    EXPECT_THROW(LocalPile(3, 0, 1, 1, 1, 1, 1, 1), std::invalid_argument);
    EXPECT_THROW(LocalPile(3, 3, 1, 1, 1, 1, NAN, 1), std::invalid_argument);
}

TEST(LocalPile, HalfStepDrawsDistinctGaussianPartnersAcrossRowsAndBatches)
{
    constexpr std::size_t width = 1029;
    LocalPile pile(3, static_cast<int>(width), 1, 1, 1, .1, .2, 42);
    std::vector<double> v(3 * width);
    pile.half_step(v);
    EXPECT_NE(v[0], v[1]);
    EXPECT_NE(v[0], v[1024]);
    EXPECT_NE(v[width], v[2 * width]);
    EXPECT_NE(v.back(), 0);
}

TEST(LocalPile, HalfStepRejectsIncompleteRow)
{
    LocalPile pile(3, 3, 1, 1, 1, .1, .2, 42);
    EXPECT_THROW(pile.half_step({}), std::invalid_argument);
}
