#include "atomiverse/cpu/dynamics/fix_wall_morse.h"
#include "wall_lj_helpers.h"

using ATV::cpu::md::FixWallMorse;

TEST(FixWallMorse, ConstructorChecksParameters) {
    atv_test::invalid_wall<FixWallMorse>(1.);
    for (double r : {-1., std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(FixWallMorse(0, -1, 0, 1, 1, r, 4), std::invalid_argument);
    EXPECT_NO_THROW(FixWallMorse(0, -1, 0, 1, 1, 0, 4));
}

TEST(FixWallMorse, LaunchAddsRequestedOwnedContributions) {
    // alpha = log(2), so the unshifted well is (1 - 2^(2-d))^2 - 1.
    atv_test::check_faces<FixWallMorse>(
        [](double d) { return std::pow(1 - std::exp2(2 - d), 2) - 1; },
        [](double d) {
            return std::log(4.) * (std::exp2(4 - 2 * d) - std::exp2(2 - d));
        },
        1., std::log(2.), 2.);
}

TEST(FixWallMorse, LaunchRejectsSlabBeforeWriting) {
    atv_test::rejected_slab<FixWallMorse>(2.);
}
