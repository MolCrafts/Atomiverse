#include "atomiverse/cpu/semiempirical/internal/ipea_cubic.h"
#include <gtest/gtest.h>

using ATV::cpu::semiempirical::internal::IpeaCubic;

TEST(IpeaCubic, PotentialDifferentiatesEnergyInExcessPopulations) {
    constexpr double h = 1e-5;
    for (double gamma : {0.15, -0.20}) {
        IpeaCubic term{gamma};
        for (double x : {-0.6, 0.6}) {
            EXPECT_NEAR(term.energy(x), -gamma * x * x * x / 3, 1e-16);
            EXPECT_NEAR(term.potential(x),
                        (term.energy(x + h) - term.energy(x - h)) / (2 * h),
                        1e-11);
        }
    }
}
