#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/voronoi_volume.h"
#include "atomiverse/cuda/observe/voronoi_volume.h"
#include "support/voronoi_volume.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <random>

TEST(VoronoiVolume, VolumesSplitPeriodicSlabsInRowOrder) { atv_test::check_periodic_slabs<ATV::cuda::VoronoiVolume>(); }

TEST(VoronoiVolume, VolumesPreserveObliqueCellsUnderAxisPermutations)
{
    atv_test::check_oblique_cells<ATV::cuda::VoronoiVolume>();
}

TEST(VoronoiVolume, VolumesResolveCompetingCutsUnderAxisPermutations)
{
    atv_test::check_competing_cuts<ATV::cuda::VoronoiVolume>();
}

TEST(VoronoiVolume, VolumesGivesQuarterCellForFcc) { atv_test::check_fcc_volumes<ATV::cuda::VoronoiVolume>(); }

TEST(VoronoiVolume, VolumesUseOriginalDifferencesAcrossPeriodicSeams)
{
    ATV::cpu::Frame f(2);
    f.box = ATV::cpu::Box::orthorhombic(10, 4, 4);
    for (int i = 0; i < 2; ++i)
    {
        f.span(ATV::kAtom_y)[i] = 0;
        f.span(ATV::kAtom_z)[i] = 0;
    }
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

TEST(VoronoiVolume, VolumesBisectTranslatedAndObliquePairs)
{
    atv_test::check_periodic_pairs<ATV::cuda::VoronoiVolume>();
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

TEST(VoronoiVolume, VolumesRefineDistantCutsAcrossSearchExpansions)
{
    // The origin reaches the close pair at 16 Å only after expanding
    // its search. The refined cell must retain both cuts and still
    // expand to the periodic neighbor at -64 Å. Area is 2 Å², so
    // each slab volume equals the sum of its adjacent gaps in Å.
    constexpr double gap = 0x1p-18;
    constexpr std::array lengths{128., 1., 2.};
    constexpr std::array positions{0., 16., 16. + gap, 64.};
    constexpr std::array expected{80., 16. + gap, 48., 112. - gap};
    ATV::cpu::Frame frame(4);
    std::array axes{0, 1, 2};
    do
    {
        frame.box = ATV::cpu::Box::orthorhombic(lengths[axes[0]], lengths[axes[1]], lengths[axes[2]]);
        int d = 0;
        for (auto key : {ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z})
        {
            auto x = frame.span(key);
            for (int i = 0; i < frame.nlocal(); ++i)
                x[i] = axes[d] == 0 ? positions[i] : 0.;
            ++d;
        }
        atv_test::check_volumes<ATV::cuda::VoronoiVolume>(frame, expected);
    } while (std::ranges::next_permutation(axes).found);
}

TEST(VoronoiVolume, VolumesRetryFacesWithManyVertices)
{
    // A ring of radius 2 Å bounds a regular prism of apothem 1 Å.
    // Its end faces exceed both the initial and first retry capacities.
    constexpr int sides = 144;
    ATV::cpu::Frame f(sides + 1);
    f.box = ATV::cpu::Box::orthorhombic(10, 10, 2);
    for (int i = 0; i <= sides; ++i)
    {
        const double angle = 2 * std::numbers::pi * i / sides;
        f.span(ATV::kAtom_x)[i] = i == 0 ? 0 : 2 * std::cos(angle);
        f.span(ATV::kAtom_y)[i] = i == 0 ? 0 : 2 * std::sin(angle);
        f.span(ATV::kAtom_z)[i] = 0;
    }
    const auto volumes = ATV::cuda::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(volumes.size(), sides + 1u);
    const double central = 2 * sides * std::tan(std::numbers::pi / sides);
    EXPECT_NEAR(volumes[0], central, 1e-9 * central);
    atv_test::compare_voronoi_volumes(f, volumes);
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
    atv_test::compare_voronoi_volumes(f, ATV::cuda::VoronoiVolume{}.volumes(f));
    f.span(ATV::kAtom_y)[7] = std::numeric_limits<ATV::StorageReal>::quiet_NaN();
    EXPECT_THROW((void)ATV::cuda::VoronoiVolume{}.volumes(f), std::invalid_argument);
}

TEST(VoronoiVolume, VolumesMatchIrregularSitesInRectangularBox)
{
    ATV::cpu::Frame f(23);
    f.box = ATV::cpu::Box::orthorhombic(4.2, 6.5, 9.7);
    std::mt19937 rng(17);
    std::uniform_real_distribution<double> fraction(0, 1);
    for (int i = 0; i < f.nlocal(); ++i)
    {
        f.span(ATV::kAtom_x)[i] = fraction(rng) * f.box.length(0);
        f.span(ATV::kAtom_y)[i] = fraction(rng) * f.box.length(1);
        f.span(ATV::kAtom_z)[i] = fraction(rng) * f.box.length(2);
    }
    atv_test::compare_voronoi_volumes(f, ATV::cuda::VoronoiVolume{}.volumes(f));
}
