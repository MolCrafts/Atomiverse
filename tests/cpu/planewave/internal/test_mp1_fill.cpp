#include "atomiverse/cpu/planewave/internal/mp1_fill.h"
#include "pw_mp1_qe_pins.h"
#include <gtest/gtest.h>
#include <numbers>

namespace ATV::cpu::pw::internal {
TEST(QeMp1, FillPwSpectrumPreservesSignedTailsAndWeightedEntropy) {
    constexpr auto mp = electronic::Smearing::methfessel_paxton;
    for (std::size_t k = 0; k < 2; ++k) {
        std::vector<AccReal> levels, weights;
        for (const auto& p : qe_mp1::points[k]) {
            levels.push_back(p.x);
            weights.push_back(p.weight);
            const auto one =
                fill_pw_spectrum({p.x}, {1}, 0, 1, mp, 1, 1, p.x < 0);
            ASSERT_EQ(one.occ.size(), 1u);
            EXPECT_NEAR(one.occ.front(), p.occupation,
                        2e-13 * std::abs(p.occupation));
            EXPECT_NEAR(one.entropy, p.entropy, 2e-13 * std::abs(p.entropy));
        }
        const auto sum =
            fill_pw_spectrum(levels, weights, 0, 1, mp, 1, 1, k == 0);
        EXPECT_NEAR(sum.n_occ, qe_mp1::sums[k][0],
                    2e-13 * std::abs(qe_mp1::sums[k][0]));
        EXPECT_NEAR(sum.entropy, qe_mp1::sums[k][1],
                    2e-13 * std::abs(qe_mp1::sums[k][1]));
    }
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
