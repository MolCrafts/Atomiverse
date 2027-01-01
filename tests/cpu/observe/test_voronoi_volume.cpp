/// @file tests/cpu/observe/test_voronoi_volume.cpp
/// @brief Unit tests of `cpu::VoronoiVolume` (cpu/observe/voronoi_volume.h):
///        periodic Voronoi cell volumes (TF site-volume companion).

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/voronoi_volume.h"

using namespace ATV;

namespace
{

cpu::Frame frame_at(const std::vector<std::array<double, 3>>& pos, double Lx, double Ly, double Lz)
{
    cpu::Frame f(static_cast<int>(pos.size()));
    for (std::size_t i = 0; i < pos.size(); ++i)
    {
        f.span(kAtom_x)[i] = pos[i][0];
        f.span(kAtom_y)[i] = pos[i][1];
        f.span(kAtom_z)[i] = pos[i][2];
        f.span(kAtom_charge)[i] = 0.0;
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_tag)[i] = static_cast<int>(i) + 1;
    }
    f.box = cpu::Box::orthorhombic(Lx, Ly, Lz);
    return f;
}

} // namespace

TEST(VoronoiVolume, VolumesGivesFullBoxToSingleAtom)
{
    auto f = frame_at({{1.0, 2.0, 3.0}}, 3.0, 4.0, 5.0);
    const auto v = cpu::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(v.size(), 1u);
    EXPECT_NEAR(v[0], 60.0, 1e-10);
}

TEST(VoronoiVolume, VolumesSplitsUnequalOneDimensionalSpacing)
{
    // Sites at x = 0, 2, 5 in Lx = 10: periodic 1D widths 3.5 / 2.5 / 4.0.
    auto f = frame_at({{0.0, 2.0, 2.0}, {2.0, 2.0, 2.0}, {5.0, 2.0, 2.0}}, 10.0, 4.0, 4.0);
    const auto v = cpu::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(v.size(), 3u);
    EXPECT_NEAR(v[0], 3.5 * 16.0, 1e-9);
    EXPECT_NEAR(v[1], 2.5 * 16.0, 1e-9);
    EXPECT_NEAR(v[2], 4.0 * 16.0, 1e-9);
}

TEST(VoronoiVolume, VolumesGivesQuarterCellForFcc)
{
    // FCC conventional cell: 4 sites, each Voronoi cell (rhombic
    // dodecahedron) has volume a0^3/4 exactly.
    const double a0 = 4.07;
    auto f = frame_at(
        {{0.0, 0.0, 0.0}, {0.0, 0.5 * a0, 0.5 * a0}, {0.5 * a0, 0.0, 0.5 * a0}, {0.5 * a0, 0.5 * a0, 0.0}}, a0, a0, a0);
    const auto v = cpu::VoronoiVolume{}.volumes(f);
    const double vfcc = a0 * a0 * a0 / 4.0;
    ASSERT_EQ(v.size(), 4u);
    for (double vi : v)
        EXPECT_NEAR(vi, vfcc, vfcc * 1e-9);
}

TEST(VoronoiVolume, VolumesTileBoxForPerturbedLattice)
{
    // 2x2x2 simple cubic with deterministic asymmetric perturbations: the
    // tessellation must still tile the box exactly.
    const double a = 4.0;
    std::vector<std::array<double, 3>> pos;
    int k = 0;
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            for (int l = 0; l < 2; ++l)
            {
                const double dx = 0.3 * std::sin(1.7 * ++k);
                const double dy = 0.3 * std::cos(2.3 * k);
                const double dz = 0.3 * std::sin(3.1 * k + 0.5);
                pos.push_back({i * a + dx, j * a + dy, l * a + dz});
            }
        }
    }
    auto f = frame_at(pos, 2.0 * a, 2.0 * a, 2.0 * a);
    const auto v = cpu::VoronoiVolume{}.volumes(f);
    double sum = 0.0;
    for (double vi : v)
    {
        EXPECT_GT(vi, 0.0);
        sum += vi;
    }
    const double vbox = 8.0 * a * a * a;
    EXPECT_NEAR(sum, vbox, vbox * 1e-10);
}

TEST(VoronoiVolume, VolumesRejectsEmptyFrame)
{
    cpu::Frame f(0);
    EXPECT_THROW((void)cpu::VoronoiVolume{}.volumes(f), std::invalid_argument);
}

TEST(VoronoiVolume, VolumesRejectsTriclinicBox)
{
    auto f = frame_at({{1.0, 1.0, 1.0}}, 10.0, 10.0, 10.0);
    Mat3 cell = Mat3::diagonal(10.0, 10.0, 10.0);
    cell(0, 1) = 2.0; // shear -> triclinic
    f.box = cpu::Box(cell);
    EXPECT_THROW((void)cpu::VoronoiVolume{}.volumes(f), std::invalid_argument);
}

TEST(VoronoiVolume, VolumesRejectsOpenAxes)
{
    auto f = frame_at({{1, 2, 3}}, 10, 4, 4);
    f.box = cpu::Box(Mat3::diagonal(10, 4, 4), {true, false, true});
    EXPECT_THROW((void)cpu::VoronoiVolume{}.volumes(f), std::invalid_argument);
}

TEST(VoronoiVolume, VolumesUseRelativeCoordinatesAtCoincidenceThreshold)
{
    // The input difference rounds before minimum imaging. Wrapping the
    // endpoints separately reverses both decisions in double precision.
    auto f = frame_at({{0.1, 0, 0}, {-29.900001, 0, 0}}, 10, 4, 4);
    for (const double v : cpu::VoronoiVolume{}.volumes(f))
        EXPECT_NEAR(v, 80, 1e-9);
    f.span(kAtom_x)[0] = 10;
    f.span(kAtom_x)[1] = 1e-6;
    EXPECT_THROW((void)cpu::VoronoiVolume{}.volumes(f), std::runtime_error);
}

TEST(VoronoiVolume, VolumesResolveNarrowFacesOfAnObliquePair)
{
    // Inversion about the midpoint exchanges the two sites, even when
    // the bisectors from neighboring images cut very narrow faces.
    const auto f = frame_at({{0, 0, 0}, {1e-8, 2e-8, 1e-6}}, 10, 4, 4);
    const auto volumes = cpu::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(volumes.size(), 2u);
    for (double volume : volumes)
        EXPECT_NEAR(volume, 80, 1e-9);
}

TEST(VoronoiVolume, VolumesKeepDistinctImagesAfterLargeTranslations)
{
    // The period count exceeds 2^53. Adding one to it in double precision
    // can lose the second image. Inversion exchanges the two cells.
    const auto f = frame_at({{0, 0, 0}, {1e17 + 16, 1, 0}}, 10, 4, 4);
    const auto volumes = cpu::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(volumes.size(), 2u);
    for (double volume : volumes)
        EXPECT_NEAR(volume, 80, 1e-9);
}

TEST(VoronoiVolume, VolumesRejectsCoincidentSites)
{
    auto f = frame_at({{1.0, 1.0, 1.0}, {1.0, 1.0, 1.0}}, 10.0, 10.0, 10.0);
    EXPECT_THROW((void)cpu::VoronoiVolume{}.volumes(f), std::runtime_error);
}

TEST(VoronoiVolume, VolumesExpandPastEmptyBinsAndWrapAcrossFaces)
{
    // Twelve unequal gaps on a thin ring, with one void much wider than
    // the initial search. Each pair of bisectors spans half the two gaps.
    constexpr std::array<double, 12> x{0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66};
    std::vector<std::array<double, 3>> positions;
    positions.reserve(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
        positions.push_back({x[i] + (i % 2 == 0 ? 200 : -100), 0, 0});
    const auto f = frame_at(positions, 100, 1, 1);
    const auto volumes = cpu::VoronoiVolume{}.volumes(f);
    ASSERT_EQ(volumes.size(), x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        const double left = i == 0 ? x.back() - 100 : x[i - 1];
        const double right = i + 1 == x.size() ? x.front() + 100 : x[i + 1];
        EXPECT_NEAR(volumes[i], 0.5 * (right - left), 1e-9);
    }
}

TEST(VoronoiVolume, VolumesBisectLongBoxesInEveryOrientation)
{
    for (int axis = 0; axis < 3; ++axis)
    {
        std::array<double, 3> lengths{1, 1, 1};
        lengths[axis] = 100000;
        std::array<double, 3> second{};
        second[axis] = -17;
        const auto f = frame_at({{0, 0, 0}, second}, lengths[0], lengths[1], lengths[2]);
        const auto volumes = cpu::VoronoiVolume{}.volumes(f);
        ASSERT_EQ(volumes.size(), 2u);
        for (const double v : volumes)
            EXPECT_NEAR(v, 50000, 50000 * 1e-10);
    }
}
