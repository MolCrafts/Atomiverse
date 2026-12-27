#include "atomiverse/cpu/path/eigenvector_following.h"
#include "atomiverse/cpu/path/internal/eigenvector_following.h"
#include <gtest/gtest.h>
namespace {
using namespace ATV;
using cpu::path::EigenvectorFollowing;
using namespace cpu::path::internal;

TEST(EigenvectorFollowing, ConstructorRejectsInvalidBounds) {
    EXPECT_THROW(EigenvectorFollowing(0), std::invalid_argument);
    EXPECT_THROW(EigenvectorFollowing(.001, 1, .1), std::invalid_argument);
    EXPECT_THROW(EigenvectorFollowing(.001, .1, .5, NAN),
                 std::invalid_argument);
}
TEST(EigenvectorFollowing, TrackModePreservesSignedProjectionAcrossCrossing) {
    auto result = track_mode({-1., 2., 2.}, {.01, -.3, .4});
    EXPECT_DOUBLE_EQ(result[0], 0);
    EXPECT_NEAR(result[1], -.6, 1e-14);
    EXPECT_NEAR(result[2], .8, 1e-14);
}
TEST(EigenvectorFollowing, ModalStepClimbsWithinEuclideanRadius) {
    auto p = modal_step({-2., 2.}, {3., 4.}, {1., 0.}, 1e-8, .1);
    EXPECT_NEAR(p[0], .06, 1e-14);
    EXPECT_NEAR(p[1], -.08, 1e-14);
}
TEST(EigenvectorFollowing,
     SaddleRequiresStationarityIndexOneAndFollowedInstability) {
    std::array e{-2., 1.};
    EXPECT_TRUE(saddle(0, 1e-8, -2, 1e-8, e));
    EXPECT_FALSE(saddle(0, 1e-8, 1, 1e-8, e));
    EXPECT_FALSE(saddle(.1, 1e-8, -2, 1e-8, e));
    e[1] = -1;
    EXPECT_FALSE(saddle(0, 1e-8, -2, 1e-8, e));
}
} // namespace
