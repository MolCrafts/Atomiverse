#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/voronoi_volume.h"
#include "atomiverse/cuda/observe/voronoi_volume.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

TEST(VoronoiVolume, VolumesSplitPeriodicSlabsInRowOrder)
{
    ATV::cpu::Frame f(3);
    f.box = ATV::cpu::Box::orthorhombic(10, 4, 4);
    constexpr std::array x{15., 0., 2.};
    constexpr std::array expected{64., 56., 40.};
    std::array rows{0, 1, 2};
    do
    {
        for (int i = 0; i < 3; ++i)
        {
            f.span(ATV::kAtom_x)[i] = x[rows[i]];
            f.span(ATV::kAtom_y)[i] = 0;
            f.span(ATV::kAtom_z)[i] = 0;
        }
        const auto reference = ATV::cpu::VoronoiVolume{}.volumes(f);
        const auto v = ATV::cuda::VoronoiVolume{}.volumes(f);
        ASSERT_EQ(v.size(), 3u);
        ASSERT_EQ(reference.size(), v.size());
        for (int i = 0; i < 3; ++i)
        {
            EXPECT_NEAR(v[i], expected[rows[i]], 1e-9);
            EXPECT_NEAR(v[i], reference[i], 1e-9 * reference[i]);
        }
        EXPECT_NEAR(v[0] + v[1] + v[2], 160, 1e-10 * 160);
    } while (std::ranges::next_permutation(rows).found);
}

TEST(VoronoiVolume, VolumesKeepBothHalfPeriodImagesInFcc)
{
    // FCC sites share a conventional cube equally by translation symmetry.
    ATV::cpu::Frame f(4);
    f.box = ATV::cpu::Box::cubic(4.07);
    for (int i = 0; i < 4; ++i)
    {
        f.span(ATV::kAtom_x)[i] = (i & 1) * 2.035;
        f.span(ATV::kAtom_y)[i] = (i >> 1) * 2.035;
        f.span(ATV::kAtom_z)[i] = (i == 1 || i == 2) ? 2.035 : 0;
    }
    const auto reference = ATV::cpu::VoronoiVolume{}.volumes(f);
    const auto v = ATV::cuda::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(v.size(), 4u);
    ASSERT_EQ(reference.size(), v.size());
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(v[i], 16.85478575, 1e-9 * 16.85478575);
        EXPECT_NEAR(v[i], reference[i], 1e-9 * reference[i]);
    }
}

TEST(VoronoiVolume, VolumesUseOriginalDifferencesAcrossPeriodicSeams)
{
    ATV::cpu::Frame f(2);
    f.box = ATV::cpu::Box::orthorhombic(10, 4, 4);
    for (int i = 0; i < 2; ++i)
    {
        f.span(ATV::kAtom_x)[i] = i * (1e17 + 16);
        f.span(ATV::kAtom_y)[i] = i;
        f.span(ATV::kAtom_z)[i] = 0;
    }
    for (double value : ATV::cuda::VoronoiVolume{}.volumes(f))
        EXPECT_NEAR(value, 80, 1e-9);
    f.span(ATV::kAtom_y)[1] = 0;
    f.span(ATV::kAtom_x)[0] = 0.1;
    f.span(ATV::kAtom_x)[1] = -29.900001;
    const auto reference = ATV::cpu::VoronoiVolume{}.volumes(f);
    const auto v = ATV::cuda::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(v.size(), 2u);
    ASSERT_EQ(reference.size(), v.size());
    for (int i = 0; i < 2; ++i)
        EXPECT_NEAR(v[i], reference[i], 1e-9 * reference[i]);
    f.span(ATV::kAtom_x)[0] = 10;
    f.span(ATV::kAtom_x)[1] = 1e-6;
    EXPECT_THROW((void)ATV::cuda::VoronoiVolume{}.volumes(f), std::runtime_error);
}

TEST(VoronoiVolume, VolumesResolveNarrowFacesOfAnObliquePair)
{
    ATV::cpu::Frame f(2);
    f.box = ATV::cpu::Box::orthorhombic(10, 4, 4);
    for (int i = 0; i < 2; ++i)
    {
        f.span(ATV::kAtom_x)[i] = i * 1e-8;
        f.span(ATV::kAtom_y)[i] = i * 2e-8;
        f.span(ATV::kAtom_z)[i] = i * 1e-6;
    }
    const auto reference = ATV::cpu::VoronoiVolume{}.volumes(f);
    const auto v = ATV::cuda::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(v.size(), 2u);
    ASSERT_EQ(reference.size(), v.size());
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(v[i], 80, 1e-9);
        EXPECT_NEAR(v[i], reference[i], 1e-9 * reference[i]);
    }
}

TEST(VoronoiVolume, VolumesRejectCoincidentImages)
{
    ATV::cpu::Frame f(2);
    f.box = ATV::cpu::Box::orthorhombic(1000, 1, 1);
    for (int i = 0; i < 2; ++i)
    {
        f.span(ATV::kAtom_x)[i] = 1000 * i;
        f.span(ATV::kAtom_y)[i] = 0;
        f.span(ATV::kAtom_z)[i] = 0;
    }
    EXPECT_THROW((void)ATV::cuda::VoronoiVolume{}.volumes(f), std::runtime_error);
}

TEST(VoronoiVolume, VolumesPreserveThinPeriodicCells)
{
    ATV::cpu::Frame f(2);
    f.box = ATV::cpu::Box::orthorhombic(1000, 1, 1);
    for (int i = 0; i < 2; ++i)
    {
        f.span(ATV::kAtom_x)[i] = 100 * i;
        f.span(ATV::kAtom_y)[i] = 0;
        f.span(ATV::kAtom_z)[i] = 0;
    }
    auto v = ATV::cuda::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(v.size(), 2u);
    for (double value : v)
        EXPECT_NEAR(value, 500, 1e-9);
}

TEST(VoronoiVolume, VolumesRetryDenseSlabs)
{
    ATV::cpu::Frame f(514);
    f.box = ATV::cpu::Box::orthorhombic(100, 100, 100);
    for (int i = 0; i < 514; ++i)
    {
        f.span(ATV::kAtom_x)[i] = i * 0.001;
        f.span(ATV::kAtom_y)[i] = 0;
        f.span(ATV::kAtom_z)[i] = 0;
    }
    const auto reference = ATV::cpu::VoronoiVolume{}.volumes(f);
    const auto volumes = ATV::cuda::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(volumes.size(), 514u);
    ASSERT_EQ(reference.size(), volumes.size());
    double total = 0;
    for (int i = 0; i < 514; ++i)
    {
        double expected = i == 0 || i == 513 ? 497440. : 10.;
        if constexpr (sizeof(ATV::StorageReal) == sizeof(float))
        {
            // Slab boundaries bisect the stored (rounded) coordinates.
            auto x = f.span(ATV::kAtom_x);
            double left = i ? x[i - 1] : x[513] - 100.;
            double right = i == 513 ? 100. : x[i + 1];
            expected = 5000 * (right - left);
        }
        EXPECT_NEAR(volumes[i], expected, 1e-6);
        EXPECT_NEAR(volumes[i], reference[i], 1e-9 * reference[i]);
        total += volumes[i];
    }
    EXPECT_NEAR(total, 1e6, 1e-10 * 1e6);
}

TEST(VoronoiVolume, VolumesMatchPerturbedPeriodicCellsAndRejectCorruptedRow)
{
    ATV::cpu::Frame f(27);
    f.box = ATV::cpu::Box::orthorhombic(9, 12, 15);
    for (int i = 0; i < 27; ++i)
    {
        f.span(ATV::kAtom_x)[i] = 3 * (i % 3) + 0.2 * std::sin(1.7 * i);
        f.span(ATV::kAtom_y)[i] = 4 * (i / 3 % 3) + 0.3 * std::cos(2.1 * i);
        const int layer = i / 9;
        f.span(ATV::kAtom_z)[i] = 5 * layer + 0.4 * std::sin(0.7 * i);
    }
    const auto reference = ATV::cpu::VoronoiVolume{}.volumes(f);
    const auto result = ATV::cuda::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(result.size(), reference.size());
    double volume = 0;
    for (std::size_t i = 0; i < result.size(); ++i)
    {
        EXPECT_NEAR(result[i], reference[i], 1e-9 * reference[i]);
        volume += result[i];
    }
    EXPECT_NEAR(volume, 1620, 1e-10 * 1620);
    f.span(ATV::kAtom_y)[7] = std::numeric_limits<ATV::StorageReal>::quiet_NaN();
    EXPECT_THROW((void)ATV::cuda::VoronoiVolume{}.volumes(f), std::invalid_argument);
}
