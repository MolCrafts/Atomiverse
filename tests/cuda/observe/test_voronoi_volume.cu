#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/observe/voronoi_volume.cuh"
#include <gtest/gtest.h>

TEST(VoronoiVolume, VolumesSplitPeriodicSlabsInRowOrder) {
    ATV::cpu::Frame f(3);
    f.box = ATV::cpu::Box::orthorhombic(10, 4, 4);
    for (int i = 0; i < 3; ++i) {
        f.span(ATV::kAtom_x)[i] = i == 0 ? 15 : (i == 1 ? 0 : 2);
        f.span(ATV::kAtom_y)[i] = 0;
        f.span(ATV::kAtom_z)[i] = 0;
    }
    auto v = ATV::cuda::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(v.size(), 3u);
    EXPECT_NEAR(v[0], 64, 1e-9);
    EXPECT_NEAR(v[1], 56, 1e-9);
    EXPECT_NEAR(v[2], 40, 1e-9);
}

TEST(VoronoiVolume, VolumesRejectCoincidentImages) {
    ATV::cpu::Frame f(2);
    f.box = ATV::cpu::Box::orthorhombic(1000, 1, 1);
    for (int i = 0; i < 2; ++i) {
        f.span(ATV::kAtom_x)[i] = 1000 * i;
        f.span(ATV::kAtom_y)[i] = 0;
        f.span(ATV::kAtom_z)[i] = 0;
    }
    EXPECT_THROW(ATV::cuda::VoronoiVolume{}.volumes(f), std::runtime_error);
}

TEST(VoronoiVolume, VolumesPreserveThinPeriodicCells) {
    ATV::cpu::Frame f(2);
    f.box = ATV::cpu::Box::orthorhombic(1000, 1, 1);
    for (int i = 0; i < 2; ++i) {
        f.span(ATV::kAtom_x)[i] = 100 * i;
        f.span(ATV::kAtom_y)[i] = 0;
        f.span(ATV::kAtom_z)[i] = 0;
    }
    auto v = ATV::cuda::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(v.size(), 2u);
    for (double value : v)
        EXPECT_NEAR(value, 500, 1e-9);
}

TEST(VoronoiVolume, VolumesRetryDenseSlabs) {
    ATV::cpu::Frame f(514);
    f.box = ATV::cpu::Box::orthorhombic(100, 100, 100);
    for (int i = 0; i < 514; ++i) {
        f.span(ATV::kAtom_x)[i] = i * 0.001;
        f.span(ATV::kAtom_y)[i] = 0;
        f.span(ATV::kAtom_z)[i] = 0;
    }
    auto volumes = ATV::cuda::VoronoiVolume{}.volumes(f);
    for (int i = 0; i < 514; ++i) {
        double expected = i == 0 || i == 513 ? 497440. : 10.;
        if constexpr (sizeof(ATV::StorageReal) == sizeof(float)) {
            // Slab boundaries bisect the stored (rounded) coordinates.
            auto x = f.span(ATV::kAtom_x);
            double left = i ? x[i - 1] : x[513] - 100.;
            double right = i == 513 ? 100. : x[i + 1];
            expected = 5000 * (right - left);
        }
        EXPECT_NEAR(volumes[i], expected, 1e-6);
    }
}
