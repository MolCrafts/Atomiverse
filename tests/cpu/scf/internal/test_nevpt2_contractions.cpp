#include "atomiverse/cpu/scf/internal/nevpt2_contractions.h"
#include <gtest/gtest.h>

namespace {
using namespace ATV::cpu::scf;
TEST(Nevpt2Contractions, Nevpt2CorrectionGroupsSpinsAndRepeatedParticles) {
    // Doubly occupied active level at -1, external level at +2.
    // Two singles of amplitude 0.3, one opposite-spin double of 0.2.
    xt::xtensor<double, 2> h = {{-1, 0.3}, {0.3, 2}};
    xt::xtensor<double, 4> g = xt::zeros<double>({2, 2, 2, 2});
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            g(i, 1 - i, j, 1 - j) = 0.2;
    CiSolution ci{-2, {1.0}, {1}, {1}};
    // Virtual Fock energy is 2 - (10|01).
    EXPECT_NEAR(internal::nevpt2_correction(h, g, ci, 0, 1, 0),
                -2 * 0.09 / 2.8 - 0.04 / 5.6, 1e-13);
}
TEST(Nevpt2Contractions, Nevpt2CorrectionIncludesCoreExchange) {
    xt::xtensor<double, 2> h = xt::zeros<double>({5, 5});
    h(0, 0) = -3;
    h(1, 1) = -2;
    h(3, 3) = 1;
    h(4, 4) = 2;
    xt::xtensor<double, 4> g = xt::zeros<double>({5, 5, 5, 5});
    // Distinct core and virtual pairs with direct and exchanged couplings.
    for (int a : {3, 4}) {
        int b = 7 - a;
        for (int i : {0, a})
            for (int j : {1, b})
                g(i, a - i, j, 1 + b - j) = g(j, 1 + b - j, i, a - i) =
                    a == 3 ? 0.3 : 0.1;
    }
    CiSolution ci{-10, {1.0}, {0}, {0}};
    EXPECT_NEAR(internal::nevpt2_correction(h, g, ci, 2, 1, 0),
                -2 * (0.3 * 0.5 - 0.1 * 0.1) / 8, 1e-13);
}
TEST(Nevpt2Contractions, Nevpt2CorrectionIgnoresNullProjectors) {
    xt::xtensor<double, 2> h = xt::zeros<double>({2, 2});
    xt::xtensor<double, 4> g = xt::zeros<double>({2, 2, 2, 2});
    CiSolution ci{0, {1.0}, {1}, {1}};
    EXPECT_EQ(internal::nevpt2_correction(h, g, ci, 0, 1, 0), 0);
    EXPECT_EQ(internal::nevpt2_correction(h, g, ci, 0, 2, 0), 0);
}
} // namespace
