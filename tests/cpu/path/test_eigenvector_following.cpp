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
    Vector result{.01, -.3, .4};
    track_mode({-1., 2., 2.}, result);
    EXPECT_DOUBLE_EQ(result[0], 0);
    EXPECT_NEAR(result[1], -.6, 1e-14);
    EXPECT_NEAR(result[2], .8, 1e-14);
}
TEST(EigenvectorFollowing, ModalStepClimbsWithinEuclideanRadius) {
    Vector p(2), numerator(2);
    modal_step({-2., 2.}, {3., 4.}, {1., 0.}, 1e-8, .1, numerator, p);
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

TEST(EigenvectorFollowing, RunSymmetrizesRichardsonHessianAtInitialPoint) {
    cpu::Frame f(1);
    f.span(kAtom_tag)[0] = 1;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        f.span(key)[0] = 0;
    // At this offset the stored half and whole probes differ from h/2 and h.
    constexpr double origin = sizeof(StorageReal) == 8 ? 1099511627776. : 2048.;
    f.span(kAtom_x)[0] = origin;
    EigenvectorFollowing search(.0011);
    search.set_force_fn([](cpu::Frame& image) {
        double x = image.span(kAtom_x)[0] - origin, y = image.span(kAtom_y)[0];
        image.meta.get(kEnergy) = 1;
        // Asymmetric cross derivatives average to 3. The xy block
        // [-4,3;3,4] then has eigenvalues +/-5.
        image.span(kAtom_fx)[0] = 4 * x * (1 - x * x) - 2 * y;
        image.span(kAtom_fy)[0] = -4 * x - 4 * y;
        image.span(kAtom_fz)[0] = -2 * image.span(kAtom_z)[0];
    });
    search.run(f, 0);
    ASSERT_EQ(search.spectrum().size(), 3u);
    EXPECT_NEAR(search.spectrum()[0], -5, 1e-12);
    EXPECT_NEAR(search.spectrum()[1], 2, 1e-12);
    EXPECT_NEAR(search.spectrum()[2], 5, 1e-12);
}

TEST(EigenvectorFollowing, RunRejectsInconsistentTrialsWithoutPublishingThem) {
    cpu::Frame f(1);
    f.span(kAtom_tag)[0] = 1;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        f.span(key)[0] = 0;
    EigenvectorFollowing search(.125);
    int samples = 0;
    search.set_force_fn([&](cpu::Frame& image) {
        // One base evaluation and four probes per coordinate.
        bool trial = ++samples > 13;
        image.meta.get(kEnergy) = trial ? 42 : 1;
        image.meta.get(kStress).fill(trial ? 9 : 3);
        image.span(kAtom_fx)[0] = trial ? 100 : 1 + 2 * image.span(kAtom_x)[0];
        image.span(kAtom_fy)[0] = -2 * image.span(kAtom_y)[0];
        image.span(kAtom_fz)[0] = -2 * image.span(kAtom_z)[0];
    });
    EXPECT_EQ(search.run(f, 1), 0);
    EXPECT_FALSE(search.converged());
    EXPECT_GT(search.rejections(), 0);
    EXPECT_EQ(samples, 13 + search.rejections());
    EXPECT_EQ(f.span(kAtom_x)[0], 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 1);
    EXPECT_EQ(f.meta.get(kEnergy), 1);
    EXPECT_EQ(f.meta.get(kStress)[0], 3);
    EXPECT_NEAR(search.curvature(), -2, 1e-12);
}
} // namespace
