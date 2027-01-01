#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/voronoi_volume.h"

#include <algorithm>
#include <array>
#include <gtest/gtest.h>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace atv_test
{
inline void expect_volume_rows(std::span<const double> actual, std::span<const double> expected,
                               double absolute_limit = std::numeric_limits<double>::max())
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
    {
        EXPECT_GT(expected[i], 0);
        EXPECT_GT(actual[i], 0);
        EXPECT_NEAR(actual[i], expected[i], std::min(absolute_limit, 1e-9 * expected[i])) << "row " << i;
    }
}

// Check every device row against the CPU tessellation, even for cells
// with identical analytic volumes.
inline void compare_voronoi_volumes(const ATV::cpu::Frame& frame, std::span<const double> device)
{
    const auto reference = ATV::cpu::VoronoiVolume{}.volumes(frame);
    ASSERT_EQ(reference.size(), static_cast<std::size_t>(frame.nlocal()));
    expect_volume_rows(device, reference);
    for (const auto values : {std::span<const double>(reference), device})
        EXPECT_NEAR(std::accumulate(values.begin(), values.end(), 0.), frame.box.volume(), 1e-10 * frame.box.volume());
}

template <class Method>
std::vector<double> check_volumes(const ATV::cpu::Frame& frame, std::span<const double> expected,
                                  double absolute_limit = std::numeric_limits<double>::max())
{
    auto v = Method{}.volumes(frame);
    expect_volume_rows(v, expected, absolute_limit);
    if constexpr (std::is_same_v<Method, ATV::cpu::VoronoiVolume>)
    {
        EXPECT_NEAR(std::accumulate(v.begin(), v.end(), 0.), frame.box.volume(), 1e-10 * frame.box.volume());
    }
    else
    {
        compare_voronoi_volumes(frame, v);
    }
    return v;
}

template <class Method>
void check_coincidence_threshold()
{
    // The input difference rounds before minimum imaging. Wrapping the
    // endpoints separately reverses both decisions in double precision.
    ATV::cpu::Frame f(2);
    f.box = ATV::cpu::Box::orthorhombic(10, 4, 4);
    for (int i = 0; i < 2; ++i)
    {
        f.span(ATV::kAtom_y)[i] = 0;
        f.span(ATV::kAtom_z)[i] = 0;
    }
    auto x = f.span(ATV::kAtom_x);
    x[0] = 0.1;
    x[1] = -29.900001;
    check_volumes<Method>(f, std::array{80., 80.}, 1e-9);
    x[0] = 10;
    x[1] = 1e-6;
    EXPECT_THROW((void)Method{}.volumes(f), std::runtime_error);
}

template <class Method>
void check_periodic_slabs()
{
    ATV::cpu::Frame f(3);
    f.box = ATV::cpu::Box::orthorhombic(10, 4, 4);
    // Half the two adjacent gaps times the transverse area of 16 Å².
    constexpr std::array x{0., 2., 15.};
    constexpr std::array volume{56., 40., 64.};
    std::array rows{0, 1, 2};
    do
    {
        std::array<double, 3> expected{};
        for (int i = 0; i < 3; ++i)
        {
            f.span(ATV::kAtom_x)[i] = x[rows[i]];
            f.span(ATV::kAtom_y)[i] = 2;
            f.span(ATV::kAtom_z)[i] = 2;
            expected[i] = volume[rows[i]];
        }
        check_volumes<Method>(f, expected, 1e-9);
    } while (std::ranges::next_permutation(rows).found);
    // Moving the middle site changes two volumes without changing the total.
    f.span(ATV::kAtom_x)[0] = 0;
    f.span(ATV::kAtom_x)[1] = 2.25;
    f.span(ATV::kAtom_x)[2] = 5;
    check_volumes<Method>(f, std::array{58., 40., 62.}, 1e-9);

    // Tilting the two bisectors adds tilt^2/gap to their separation.
    // The periodic transverse images remove the same volume at the edges.
    // Inversion exchanges the outer cells, even in a very long box.
    constexpr auto gap = static_cast<ATV::StorageReal>(1.1e-6);
    f.span(ATV::kAtom_x)[1] = gap;
    f.span(ATV::kAtom_x)[2] = -gap;
    for (double length : {10., 80., 100000.})
    {
        f.box = ATV::cpu::Box::orthorhombic(length, 1, 1);
        for (double tilt : {0., 1e-12})
        {
            f.span(ATV::kAtom_y)[0] = 0;
            f.span(ATV::kAtom_y)[1] = tilt;
            f.span(ATV::kAtom_y)[2] = -tilt;
            const double outer = (length - gap) / 2;
            check_volumes<Method>(f, std::array<double, 3>{gap, outer, outer});
        }
    }
    // In a unit transverse section the central strip has width w.
    // At |y| = 1/2 - t a periodic copy starts to narrow it with slope
    // 1/g, leaving two triangles of height g*w before the strip closes.
    f.box = ATV::cpu::Box::orthorhombic(100000, 1, 1);
    f.span(ATV::kAtom_x)[1] = 2e-6;
    f.span(ATV::kAtom_y)[1] = 3e-6;
    const double g = f.span(ATV::kAtom_x)[1];
    const double t = f.span(ATV::kAtom_y)[1];
    f.span(ATV::kAtom_x)[2] = -g;
    f.span(ATV::kAtom_y)[2] = -t;
    const double w = g + t * t / g;
    const double central = w * (1 - 2 * t + g * w);
    const auto tilted = Method{}.volumes(f);
    ASSERT_EQ(tilted.size(), 3u);
    EXPECT_NEAR(tilted[0], central, 1e-9 * central);
    if constexpr (!std::is_same_v<Method, ATV::cpu::VoronoiVolume>)
        compare_voronoi_volumes(f, tilted);

    for (int i = 0; i < 3; ++i)
        f.span(ATV::kAtom_y)[i] = 2;

    f.box = ATV::cpu::Box::orthorhombic(10, 4, 4);
    // The translated site at x = 8 Å must still resolve its partner at 3 Å.
    f.span(ATV::kAtom_x)[1] = 1e17 + 48;
    f.span(ATV::kAtom_x)[2] = 3;
    check_volumes<Method>(f, std::array{40., 56., 64.}, 1e-9);

    // One site is an image of zero. Its two separations straddle the
    // displacement where one double-precision spacing approaches 1e-6 Å.
    // The gaps are 2.1, 3.1 and 4.8 Å in either direction of translation.
    for (const double sign : {-1., 1.})
    {
        f.span(ATV::kAtom_x)[0] = sign * 4503599630.;
        f.span(ATV::kAtom_x)[1] = sign * 2.1;
        f.span(ATV::kAtom_x)[2] = sign * 5.2;
        check_volumes<Method>(f, std::array{55.2, 41.6, 63.2}, 1e-9);
    }

    // Python 3.12.12 Fraction clipping as in check_competing_cuts below.
    // Subtracting 0.1 Å changes the exact FP64 gaps. Subtracting 0.125 Å
    // from the second set preserves them, so the volumes must also agree.
    using Triple = std::array<double, 3>;
    constexpr std::array keys{ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z};
    constexpr Triple lossless{55.31986514362162, 24.680142701984455, 79.99999215439392};
    struct Translation
    {
        Triple positions, before, after;
    };
    for (const auto& [positions, before, after] : {
             Translation{{0.1, -2999.899999, 3.1},
                         {55.50000714991504, 24.50000101675027, 79.99999183333469},
                         {55.50000746825848, 24.500000698407472, 79.99999183333405}},
             Translation{{0.125, -2999.875 + 0x1p-20, 3.125}, lossless, lossless},
         })
    {
        std::array axes{0, 1, 2};
        do
        {
            Triple lengths{4, 4, 4};
            lengths[axes[0]] = 10;
            f.box = ATV::cpu::Box::orthorhombic(lengths[0], lengths[1], lengths[2]);
            auto longitudinal = f.span(keys[axes[0]]);
            do
            {
                SCOPED_TRACE(::testing::Message() << positions[0] << " Å, axes " << axes[0] << axes[1] << axes[2]
                                                  << ", rows " << rows[0] << rows[1] << rows[2]);
                Triple original{};
                Triple shifted{};
                for (int i = 0; i < 3; ++i)
                {
                    const int row = rows[i];
                    longitudinal[i] = positions[row];
                    f.span(keys[axes[1]])[i] = row == 1 ? 1e-6 : 0.;
                    f.span(keys[axes[2]])[i] = 0;
                    original[i] = before[row];
                    shifted[i] = after[row];
                }
                const auto measured = check_volumes<Method>(f, original, 1e-9);
                for (int i = 0; i < 3; ++i)
                    longitudinal[i] -= positions[0];
                const auto translated = check_volumes<Method>(f, shifted, 1e-9);
                if (before == after)
                    expect_volume_rows(translated, measured, 1e-9);
            } while (std::ranges::next_permutation(rows).found);
        } while (std::ranges::next_permutation(axes).found);
    }

    for (int i = 0; i < 3; ++i)
    {
        f.span(ATV::kAtom_y)[i] = 0;
        f.span(ATV::kAtom_z)[i] = 0;
    }

    // A common translation preserves the gaps of 2, 3 and 5.1 Å.
    f.box = ATV::cpu::Box::orthorhombic(10.1, 4, 4);
    for (const double shift : {0., 4503599625.})
    {
        f.span(ATV::kAtom_x)[0] = shift;
        f.span(ATV::kAtom_x)[1] = shift + 2;
        f.span(ATV::kAtom_x)[2] = shift + 5;
        check_volumes<Method>(f, std::array{56.8, 40., 64.8}, 1e-9);
    }

    // The nearest pair straddles the bin boundary at 128 Å. Row 1 is
    // two periods away. Rounding its displacement before wrapping changes
    // the thin central slab. Row 3 only sees the pair after expansion.
    // With a cross section of 2 Å², each volume in Å³ equals the sum
    // of the two adjacent gaps in Å.
    constexpr double center = 127.99999975;
    constexpr double image = 1152.00000075;
    constexpr double left = center - 0x1p-19;
    constexpr double right = image - 1024;
    constexpr std::array positions{center, image, left, 384.};
    constexpr std::array slab_volumes{right - left, 384 - center, center + 128, 512 - (right - left)};
    ATV::cpu::Frame ring(4);
    ring.box = ATV::cpu::Box::orthorhombic(512, 1, 2);
    for (double sign : {-1., 1.})
    {
        for (int i = 0; i < ring.nlocal(); ++i)
        {
            ring.span(ATV::kAtom_x)[i] = sign * positions[i];
            ring.span(ATV::kAtom_y)[i] = 0;
            ring.span(ATV::kAtom_z)[i] = 0;
        }
        check_volumes<Method>(ring, slab_volumes, 1e-9);
    }
}

// Python 3.12.12 Fraction, with binary input coordinates in Å. Clip
// the cuboid by 27 images per other site, rebuild caps by convex hull,
// sum tetrahedra and round each exact volume (Å³) once.
template <class Method>
void check_competing_cuts()
{
    using Point = std::array<double, 3>;
    struct Cell
    {
        double length{};
        std::vector<Point> points;
        std::vector<double> expected;
    };
    constexpr double d = 0x1p-19;
    constexpr double g = 5.206857224493433e-6;
    constexpr double t = 9 * 0x1p-20;
    for (const auto& [length, points, expected] : {
             // Move the third site across the refinement radius of the
             // first pair, then reverse the pair and perturb its image
             // by one double-precision spacing. Use exact periodic gaps.
             Cell{1988,
                  {{1.2e-6, 1.2e-6, 0}, {3976, 0, 0}, {0.013134, 0, 0}},
                  {982210499.652808, 2946310376.913633, 3928341395.433559}},
             Cell{1988,
                  {{1.2e-6, 1.2e-6, 0}, {3976, 0, 0}, {0.013136, 0, 0}},
                  {982210487.9645103, 2946310374.937561, 3928341409.0979285}},
             Cell{1988,
                  {{-3975.9999999999995, 0, 0}, {1.2e-6, 1.2e-6, 0}, {0.013138, 0, 0}},
                  {2946310000.7906466, 982210848.4512154, 3928341422.758138}},
             // A common offset changes the representable endpoints.
             // Compute these volumes directly from the shifted doubles.
             Cell{1988,
                  {{0.10000120000000001, 1.2e-6, 0}, {3976.1, 0, 0}, {0.1000024, 2.4e-6, 0}},
                  {79.26914633636353, 3928431096.3654284, 3928431096.365425}},
             Cell{1988,
                  {{0.100001, 1e-6, 0}, {3976.1, 0, 0}, {0.10000200000000001, 2e-6, 0}},
                  {93.32348401370183, 3928431089.33826, 3928431089.338256}},
             Cell{1988,
                  {{0.100001, 1e-6, 0}, {3976.1, 0, 0}, {0.113136, 0, 0}},
                  {982195443.3113059, 2946310463.968588, 3928356364.7201066}},
             // In a short box the same gap can exceed the refinement
             // radius even after tens of thousands of periods.
             Cell{0.125,
                  {{1.2e-6, 1.2e-6, 0}, {4000, 0, 0}, {0.013136, 0, 0}},
                  {0.0002954738535392983, 0.0006811159137127716, 0.00097653523274793}},
             // Reduce each input modulo the period in exact arithmetic.
             // Both outer rows are at opposite diagonal offsets from row 0.
             Cell{1988,
                  {{1.2e-6, 1.2e-6, 0}, {3976, 0, 0}, {2.4e-6, 2.4e-6, 0}},
                  {9.4851455856864, 3928431131.257427, 3928431131.257427}},
             Cell{1000,
                  {{g, g, 0}, {2000, 0, 0}, {1000 + 2 * g, 2 * g, 0}},
                  {10.413714313430056, 499999994.79314286, 499999994.79314286}},
             // Two independent narrow directions, neither close enough
             // on its own to trigger distance-based refinement.
             Cell{1,
                  {{0, 0, 0}, {t, t, 0}, {-t, -t, 0}, {0, t, t}, {0, -t, -t}},
                  {2.9466911729687507e-10, 0.24999999992633273, 0.24999999992633273, 0.24999999992633273,
                   0.24999999992633273}},
             Cell{4096,
                  {{0, 0, 0}, {0, 0, d}, {0, 0, -d}, {d, d, 0}, {-d, -d + 5 * 0x1p-53, 0}},
                  {2.9802322350493625e-8, 14316557658.166666, 14316557658.166666, 20043180710.666668, 20043180709.0}},
             Cell{1988,
                  {{0, 0, 0}, {1.2e-6, 2.4e-6, 3.6e-6}, {-1.2e-6, -2.4e-6, -3.6e-6}, {2.4e-6, -1.2e-6, 1.2e-6}},
                  {11.06600317996096, 3055446431.395648, 3382815693.007827, 1418600136.530522}},
             // Wrapping the negative components rounds the input itself.
             // Recompute the pins from these doubles across the seam.
             Cell{1988,
                  {{0, 0, 0},
                   {1.2e-6, 2.4e-6, 3.6e-6},
                   {1987.9999988, 1987.9999976, 1987.9999964},
                   {2.4e-6, 1987.9999988, 1.2e-6}},
                  {36.56701553109136, 3055446422.964102, 3382815666.5423512, 1418600145.9265313}},
         })
    {
        ATV::cpu::Frame frame(static_cast<int>(points.size()));
        frame.box = ATV::cpu::Box::cubic(length);
        std::array axes{0, 1, 2};
        do
        {
            SCOPED_TRACE(::testing::Message() << length << " Å, axes " << axes[0] << axes[1] << axes[2]);
            std::vector<std::size_t> rows(points.size());
            std::iota(rows.begin(), rows.end(), 0);
            std::vector<double> volumes(points.size());
            do
            {
                SCOPED_TRACE(::testing::Message()
                             << "first volume " << expected[0] << " Å³, rows " << rows[0] << rows[1] << rows[2]);
                for (std::size_t i = 0; i < points.size(); ++i)
                {
                    const auto row = rows[i];
                    frame.span(ATV::kAtom_x)[i] = points[row][axes[0]];
                    frame.span(ATV::kAtom_y)[i] = points[row][axes[1]];
                    frame.span(ATV::kAtom_z)[i] = points[row][axes[2]];
                    volumes[i] = expected[row];
                }
                check_volumes<Method>(frame, volumes);
            } while (points.size() == 3 && std::ranges::next_permutation(rows).found);
        } while (std::ranges::next_permutation(axes).found);
    }
}

// A close pair cuts a narrow facet near a box edge. Permuting axes
// must preserve every row as well as the total volume.
template <class Method>
void check_oblique_cells()
{
    ATV::cpu::Frame f(3);
    using Point = std::array<double, 3>;
    // For sites at +/- (d,d,0), u=x+y lies in [-d,d]. The periodic
    // images bound |x-y| by L-2d+2d²/L-(1-2d/L)|u|. Integrate with
    // Jacobian 1/2 and height L. Inversion exchanges the outer sites.
    constexpr double length = 3060;
    constexpr auto gap = static_cast<ATV::StorageReal>(1.2e-6);
    constexpr double central = gap * (2 * length * length - 5 * gap * length + 6 * gap * gap);
    constexpr double outer = (length * length * length - central) / 2;
    f.box = ATV::cpu::Box::cubic(length);
    for (int fixed = 0; fixed < 3; ++fixed)
    {
        int axis = 0;
        for (auto key : {ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z})
        {
            auto x = f.span(key);
            x[0] = 0;
            x[1] = axis++ == fixed ? 0 : gap;
            x[2] = -x[1];
        }
        check_volumes<Method>(f, std::array{central, outer, outer});
    }

    // Independent volumes (Å³) from Python 3.12.12 Fraction. Intersect
    // triples of periodic bisectors, retain feasible vertices and sum face
    // pyramids. Use units of 1e-7 Å, or 2^-20 Å for the 4096 Å box.
    // A single extra site can be closer than an opposing pair. Two
    // independent pairs confine a thin cell along both normals.
    struct Strip
    {
        double side{};
        Point first{}, second{};
        std::vector<double> expected;
    };
    constexpr double step = 0x1p-19;
    for (const auto& [side, first, second, expected] : {
             Strip{180,
                   {1.2e-6, 1.2e-6, 0},
                   {0, 0, 1.2e-6},
                   {0.038879999352000004, 2308499.9740800005, 2308499.9740800005, 1215000.0129599997}},
             Strip{831,
                   {2.2e-6, 2.2e-6, 0},
                   {0, 0, 4.4e-6},
                   {1.608815989352e-8, 95642699.51282279, 95642699.51282279, 191285395.9871772, 191285395.9871772}},
             Strip{
                 1988,
                 {2.7e-6, 2.7e-6, 0},
                 {0, 0, 2.7e-6},
                 {2.8985039901585e-8, 2291584827.9994845, 2291584827.9994845, 1636846308.0005152, 1636846308.0005152}},
             Strip{1988,
                   {2.1e-6, 0, 0},
                   {2.1e-6, 2.1e-6, 0},
                   {4.14975120438354, 1964215565.9251244, 3437377241.4064054, 2455269460.5187187}},
             Strip{4096,
                   {step, step, 0},
                   {0, step / 2, step},
                   {31.999999966472387, 25411889813.5, 28275201345.166668, 15032385545.333334}},
             Strip{1988,
                   {1.2e-6, 1.2e-6, 0},
                   {0, 1.2e-6, 1.2e-6},
                   {1.1450879980416e-8, 1964215568., 1964215568., 1964215568., 1964215568.}},
         })
    {
        ATV::cpu::Frame frame(static_cast<int>(expected.size()));
        frame.box = ATV::cpu::Box::cubic(side);
        std::array axes{0, 1, 2};
        do
        {
            int component = 0;
            for (auto key : {ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z})
            {
                auto x = frame.span(key);
                const int d = axes[component++];
                x[0] = 0;
                x[1] = first[d];
                x[2] = -first[d];
                x[3] = second[d];
                if (expected.size() == 5)
                    x[4] = -second[d];
            }
            check_volumes<Method>(frame, expected);
        } while (std::ranges::next_permutation(axes).found);
    }

    // With unequal box edges the greatest change in n.p can occur
    // along a small normal component. Exact central volumes in Å³ by
    // the Fraction construction above, now in units of 2^-22 Å.
    constexpr double unit = 0x1p-22;
    struct TiltedStrip
    {
        Point lengths;
        Point offset;
        double volume;
    };
    for (const auto& [lengths, offset, volume] : {
             TiltedStrip{{1, 6000, 3000}, {14, 2, 3}, 0.07474372554205648},
             TiltedStrip{{2200, 9000, 9}, {7, 2, 0}, 0.12509822826478967},
         })
    {
        std::array axes{0, 1, 2};
        do
        {
            f.box = ATV::cpu::Box::orthorhombic(lengths[axes[0]], lengths[axes[1]], lengths[axes[2]]);
            int d = 0;
            for (auto key : {ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z})
            {
                auto x = f.span(key);
                x[0] = 0;
                x[1] = offset[axes[d++]] * unit;
                x[2] = -x[1];
            }
            const double outside = (f.box.volume() - volume) / 2;
            check_volumes<Method>(f, std::array{volume, outside, outside});
        } while (std::ranges::next_permutation(axes).found);
    }

    // Equal x and y displacements can put two distinct intersections
    // at the same rounded polar angle on a long, narrow face.
    for (const auto& [lengths, near, far] : {
             std::array{Point{100000., 100., 1.}, Point{3e-11, 7e-11, 1.1e-6}, Point{17500., 23., 0.5}},
             std::array{Point{100000., 1., 1.}, Point{1.5e-10, 7e-11, 1.5e-5}, Point{33300., 0.25, 0.75}},
             std::array{Point{1e6, 1e6, 1.}, Point{1e-4, 1e-4, 1e-12}, Point{5e5, 333000., 0.75}},
         })
    {
        std::array axes{0, 1, 2};
        std::vector<double> original;
        do
        {
            f.box = ATV::cpu::Box::orthorhombic(lengths[axes[0]], lengths[axes[1]], lengths[axes[2]]);
            int d = 0;
            for (auto key : {ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z})
            {
                auto x = f.span(key);
                const int axis = axes[d++];
                x[0] = 0;
                x[1] = near[axis];
                x[2] = far[axis];
            }
            const auto v = Method{}.volumes(f);
            ASSERT_EQ(v.size(), 3u);
            EXPECT_NEAR(std::accumulate(v.begin(), v.end(), 0.), f.box.volume(), 1e-10 * f.box.volume());
            if (original.empty())
            {
                original = v;
            }
            else
            {
                expect_volume_rows(v, original);
            }
            if constexpr (!std::is_same_v<Method, ATV::cpu::VoronoiVolume>)
                compare_voronoi_volumes(f, v);
        } while (std::ranges::next_permutation(axes).found);
    }
}

template <class Method>
void check_fcc_volumes()
{
    // FCC translation symmetry gives each site one quarter of a 4.07 Å cube.
    constexpr double a = 4.07;
    constexpr double volume = a * a * a / 4;
    for (const int cells : {1, 2})
    {
        const int n = 4 * cells * cells * cells;
        ATV::cpu::Frame f(n);
        f.box = ATV::cpu::Box::cubic(cells * a);
        std::vector<int> rows(n);
        std::iota(rows.begin(), rows.end(), 0);
        const std::vector<double> expected(n, volume);
        const auto check_order = [&] {
            for (int i = 0; i < n; ++i)
            {
                const int cell = rows[i] / 4;
                const int basis = rows[i] % 4;
                const int layer = cell / (cells * cells);
                f.span(ATV::kAtom_x)[i] = a * (layer + 0.5 * (basis >> 1));
                f.span(ATV::kAtom_y)[i] = a * (cell / cells % cells + 0.5 * (basis & 1));
                f.span(ATV::kAtom_z)[i] = a * (cell % cells + (basis == 1 || basis == 2 ? 0.5 : 0.));
            }
            check_volumes<Method>(f, expected, volume * 1e-9);
        };
        // Exercise every ordering of the four basis sites in one cell.
        do
        {
            check_order();
        } while (cells == 1 && std::ranges::next_permutation(rows).found);
        std::ranges::shuffle(rows, std::mt19937{42});
        check_order();
        if constexpr (!std::is_same_v<Method, ATV::cpu::VoronoiVolume>)
        {
            std::mt19937 rng(17);
            std::uniform_real_distribution<double> shift(-0.08, 0.08);
            for (auto axis : {ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z})
            {
                for (int i = 0; i < n; ++i)
                    f.span(axis)[i] += shift(rng);
            }
            compare_voronoi_volumes(f, Method{}.volumes(f));
        }
    }
}

template <class Method>
void check_periodic_pairs()
{
    // Inversion about the midpoint exchanges the two sites.
    ATV::cpu::Frame f(2);
    f.box = ATV::cpu::Box::orthorhombic(10, 4, 4);
    f.span(ATV::kAtom_x)[0] = 0;
    f.span(ATV::kAtom_y)[0] = 0;
    f.span(ATV::kAtom_z)[0] = 0;
    f.span(ATV::kAtom_y)[1] = 1;
    f.span(ATV::kAtom_z)[1] = 0;
    for (const double x : {8., 1e17 + 16, 1e17 + 48, -1e17 - 48})
    {
        f.span(ATV::kAtom_x)[1] = x;
        check_volumes<Method>(f, std::array{80., 80.}, 1e-9);
    }
    f.span(ATV::kAtom_x)[1] = 1e-8;
    f.span(ATV::kAtom_y)[1] = 2e-8;
    f.span(ATV::kAtom_z)[1] = 1e-6;
    check_volumes<Method>(f, std::array{80., 80.}, 1e-9);

    // Subtracting before reduction would round 1.1e-6 Å down to 2^-20 Å.
    f.span(ATV::kAtom_x)[0] = 4503599630.;
    f.span(ATV::kAtom_x)[1] = 10.0000011;
    f.span(ATV::kAtom_y)[1] = 0;
    f.span(ATV::kAtom_z)[1] = 0;
    check_volumes<Method>(f, std::array{80., 80.}, 1e-9);
    f.span(ATV::kAtom_x)[1] = 10.0000009;
    EXPECT_THROW((void)Method{}.volumes(f), std::runtime_error);

    // Adjacent doubles here are only 2^-20 Å apart, below the cutoff.
    f.box = ATV::cpu::Box::orthorhombic(10.4, 4, 4);
    f.span(ATV::kAtom_x)[0] = 4503599627.370496;
    f.span(ATV::kAtom_x)[1] = 4503599627.370495;
    EXPECT_THROW((void)Method{}.volumes(f), std::runtime_error);

    f.box = ATV::cpu::Box::orthorhombic(100000, 100000, 1);
    f.span(ATV::kAtom_x)[0] = 0;
    f.span(ATV::kAtom_x)[1] = 1e-6;
    f.span(ATV::kAtom_y)[1] = 1e-7;
    f.span(ATV::kAtom_z)[1] = 2e-7;
    check_volumes<Method>(f, std::array{5e9, 5e9}, 5e9 * 1e-9);
    // The image bisector almost parallels a self-image face.
    f.span(ATV::kAtom_x)[1] = 7.4e-7;
    f.span(ATV::kAtom_y)[1] = -6.7e-7;
    f.span(ATV::kAtom_z)[1] = 9.1e-8;
    check_volumes<Method>(f, std::array{5e9, 5e9}, 5e9 * 1e-9);
    // The oblique cut crosses the broad face near two opposite corners.
    f.span(ATV::kAtom_x)[1] = 1e-10;
    f.span(ATV::kAtom_y)[1] = 1e-10;
    f.span(ATV::kAtom_z)[1] = 1e-5;
    check_volumes<Method>(f, std::array{5e9, 5e9}, 5e9 * 1e-9);

    // Two periodic cuts move a face by less than 1e-12 Å. Inversion
    // still gives each site half the volume, at either scale.
    for (double scale : {1., 100.})
    {
        f.box = ATV::cpu::Box::orthorhombic(1e-5 * scale, 2e-9 * scale, 1e-5 * scale);
        f.span(ATV::kAtom_x)[1] = 2e-6 * scale;
        f.span(ATV::kAtom_y)[1] = 5e-10 * scale;
        f.span(ATV::kAtom_z)[1] = 0;
        const double half = 0.5 * f.box.volume();
        check_volumes<Method>(f, std::array{half, half});
    }
}
} // namespace atv_test
