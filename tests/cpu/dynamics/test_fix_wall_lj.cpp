#include "atomiverse/cpu/dynamics/fix_wall_lj.h"
#include "wall_lj_helpers.h"

using ATV::cpu::md::FixWallLJ126;
using ATV::cpu::md::FixWallLJ93;

TEST(FixWallLJ93, ConstructorRejectsInvalidParameters) {
    atv_test::invalid_wall<FixWallLJ93>();
}
TEST(FixWallLJ126, ConstructorRejectsInvalidParameters) {
    atv_test::invalid_wall<FixWallLJ126>();
}

// epsilon = 1/2, sigma = 2. Supply the unshifted coefficients independently.
TEST(FixWallLJ93, LaunchAddsRequestedOwnedContributions) {
    atv_test::wall_faces<FixWallLJ93>(9, 3, 512. / 15, 4);
}
TEST(FixWallLJ126, LaunchAddsRequestedOwnedContributions) {
    atv_test::wall_faces<FixWallLJ126>(12, 6, 8192, 128);
}
TEST(FixWallLJ93, LaunchRejectsSlabBeforeWriting) {
    atv_test::rejected_slab<FixWallLJ93>();
}
TEST(FixWallLJ126, LaunchRejectsSlabBeforeWriting) {
    atv_test::rejected_slab<FixWallLJ126>();
}
