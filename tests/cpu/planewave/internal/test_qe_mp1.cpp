#include "atomiverse/cpu/planewave/internal/qe_mp1.h"
#include <gtest/gtest.h>

namespace ATV::cpu::pw::internal {
TEST(QeMp1, FillPwSpectrumPreservesSignedTailsAndWeightedEntropy) {
    constexpr auto mp = electronic::Smearing::methfessel_paxton;
    const double edge = std::sqrt(200.);
    const double floor = std::exp(-200.) * std::numbers::inv_sqrtpi;
    const auto fill = fill_pw_spectrum({edge, 50., -50.}, {.25, .75, 1.}, 0.,
                                       1., mp, 1, 1., 1);
    EXPECT_NEAR(fill.occ[0], -edge * floor / 2, 1e-99);
    EXPECT_NEAR(fill.occ[1], -25 * floor, 1e-99);
    EXPECT_EQ(fill.occ[2], 1.);
    EXPECT_EQ(fill.n_occ, 1.);
    EXPECT_NEAR(fill.entropy, (-399 * .25 - 4999 * 1.75) * floor / 4, 1e-96);

    const auto tail = fill_pw_spectrum({50.}, {.5}, 0., 1., mp, 1, 1., 0);
    EXPECT_NEAR(tail.n_occ, -12.5 * floor, 1e-99);
    EXPECT_THROW(fill_pw_spectrum({50.}, {.5}, 0., 1., mp, 1, 1., 1),
                 std::runtime_error);
}

TEST(QeMp1, FillPwSpectrumLeavesOtherSmearingLawsUnchanged) {
    constexpr auto mp = electronic::Smearing::methfessel_paxton;
    EXPECT_EQ(fill_pw_spectrum({50.}, {1.}, 0., 1., mp, 2, 1., 0).occ[0], 0.);
    EXPECT_EQ(fill_pw_spectrum({50.}, {1.}, 0., 1., mp, 1, 2., 0).occ[0], 0.);
    const auto fill =
        fill_pw_spectrum({-14., 14.}, {1., 1.}, 0., 1., mp, 1, 1., 1);
    EXPECT_EQ(fill.occ[1], electronic::smear_f_spinless(14., mp, 1));
}
} // namespace ATV::cpu::pw::internal
