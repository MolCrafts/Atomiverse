#include "atomiverse/cpu/planewave/internal/pw_mp1.h"
#include "pw_mp1_qe_pins.h"
#include <gtest/gtest.h>

TEST(PwMp1, FillMp1MatchesSignedQeTailsAndWeightedSums) {
    for (std::size_t k = 0; k < 2; ++k) {
        std::vector<ATV::AccReal> levels, weights;
        for (const auto& p : qe_mp1::points[k]) {
            levels.push_back(p.x);
            weights.push_back(p.weight);
            auto one = ATV::cpu::pw::internal::fill_mp1({p.x}, {1}, 0, 1);
            ASSERT_EQ(one.occ.size(), 1u);
            EXPECT_NEAR(one.occ.front(), p.occupation,
                        2e-13 * std::abs(p.occupation));
            EXPECT_NEAR(one.entropy, p.entropy, 2e-13 * std::abs(p.entropy));
        }
        auto sum = ATV::cpu::pw::internal::fill_mp1(levels, weights, 0, 1);
        EXPECT_NEAR(sum.n_occ, qe_mp1::sums[k][0],
                    2e-13 * std::abs(qe_mp1::sums[k][0]));
        EXPECT_NEAR(sum.entropy, qe_mp1::sums[k][1],
                    2e-13 * std::abs(qe_mp1::sums[k][1]));
    }
}
