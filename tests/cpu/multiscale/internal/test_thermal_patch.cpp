/// @file tests/cpu/multiscale/internal/test_thermal_patch.cpp
/// @brief A labeled four-atom patch among six owned rows.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/thermal_patch.h"

namespace
{
using namespace ATV;
using cpu::multiscale::internal::kAtomThermal;
using cpu::multiscale::internal::thermal_patch;

constexpr TagInt kLast = std::numeric_limits<TagInt>::max();

cpu::Frame sample(unsigned flags = kColMigrate)
{
    cpu::Frame frame(6);
    frame.block("atoms").insert("thermal", {ColDType::Int, 1, ColGroup::Core, 0, flags, kDynamicFieldId});
    constexpr std::array<TagInt, 6> tags{kLast, 5, 0, 7, 13, 99};
    for (int i = 0; i < 6; ++i)
    {
        frame.span(kAtom_tag)[i] = tags[i];
        frame.span(kAtomThermal)[i] = static_cast<int>(i != 1 && i != 5);
        frame.span(kAtom_mass)[i] = i == 1 ? 11 : 3;
        frame.span(kAtom_x)[i] = 10 * i;
        frame.span(kAtom_y)[i] = 10 * i + 1;
        frame.span(kAtom_z)[i] = 10 * i + 2;
        frame.span(kAtom_vx)[i] = -10 * i - 3;
        frame.span(kAtom_vy)[i] = -10 * i - 4;
        frame.span(kAtom_vz)[i] = -10 * i - 5;
    }
    return frame;
}

TEST(ThermalPatch, ThermalPatchTracksMembersThroughRowMigrationWithoutAnIndex)
{
    auto frame = sample();
    frame.set_capacity(9);
    frame.span(kAtom_vz)[5] = std::numeric_limits<StorageReal>::quiet_NaN();
    frame.box = cpu::Box(Mat3::cubic(100), {false, false, false});
    ASSERT_TRUE(frame.meta.get(cpu::kTagIndex).empty());
    const auto first = thermal_patch(frame);
    constexpr std::array<TagInt, 6> order{99, 7, kLast, 5, 13, 0};
    ASSERT_TRUE(frame.restore_import_order(order.data(), 6));
    frame.release_tag_index();
    const auto second = thermal_patch(frame);
    EXPECT_TRUE(frame.meta.get(cpu::kTagIndex).empty());
    EXPECT_TRUE(std::isnan(frame.span(kAtom_vz)[0]));

    // Tag order 0, 7, 13, MAX corresponds to original rows 2, 3, 4, 0.
    const std::vector<int> original{2, 3, 4, 0};
    EXPECT_EQ(first.rows, original);
    EXPECT_EQ(second.rows, (std::vector<int>{5, 1, 4, 2}));
    for (const auto* patch : {&first, &second})
    {
        EXPECT_EQ(patch->tags, (std::vector<TagInt>{0, 7, 13, kLast}));
        EXPECT_EQ(patch->mass, 3);
        ASSERT_EQ(patch->positions.size(), 4U);
        ASSERT_EQ(patch->velocities.size(), 4U);
        for (int i = 0; i < 4; ++i)
        {
            for (int d = 0; d < 3; ++d)
            {
                EXPECT_EQ(patch->positions[i][d], 10 * original[i] + d);
                EXPECT_EQ(patch->velocities[i][d], -10 * original[i] - 3 - d);
            }
        }
    }
}

TEST(ThermalPatch, ThermalPatchRejectsPeriodicGhostAndIncompleteFrames)
{
    auto frame = sample();
    frame.box = cpu::Box(Mat3::cubic(100), {false, true, false});
    EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
    frame.box = {};
    frame.set_nlocal(5);
    frame.set_nghost(1);
    EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
    frame.set_nghost(0);
    frame.block("atoms").set_rows(4);
    EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
    frame.blocks.clear();
    EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
    frame = sample();
    frame.meta = {};
    EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
}

TEST(ThermalPatch, ThermalPatchRejectsMissingUnsetOrNonscalarFields)
{
    for (const auto* key : {"thermal", "tag", "mass", "x", "y", "z", "vx", "vy", "vz"})
    {
        SCOPED_TRACE(key);
        auto frame = sample();
        frame.block("atoms").mark_unset(key);
        EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
        frame = sample();
        frame.block("atoms").restride(key, 2);
        EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
        frame.block("atoms").erase(key);
        EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
    }
}

TEST(ThermalPatch, ThermalPatchRequiresMigratingBinaryMembershipAndAtLeastFourMembers)
{
    EXPECT_THROW((void)thermal_patch(sample(kColExchange)), std::invalid_argument);
    auto frame = sample();
    for (int flag : {-1, 2})
    {
        frame.span(kAtomThermal)[5] = flag;
        EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
    }
    frame.span(kAtomThermal)[5] = 0;
    frame.span(kAtomThermal)[0] = 0;
    EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
    frame.block("atoms").erase("thermal");
    frame.block("atoms").insert("thermal", {ColDType::Tag, 1, ColGroup::Core, 0, kColMigrate});
    EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
}

TEST(ThermalPatch, ThermalPatchRejectsAmbiguousTagsEvenOutsideThePatch)
{
    for (int row : {1, 2})
    {
        auto frame = sample();
        for (TagInt tag : {-1, 7, 99})
        {
            frame.span(kAtom_tag)[row] = tag;
            EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
        }
    }
}

TEST(ThermalPatch, ThermalPatchRejectsUnequalNonpositiveOrNonfiniteMass)
{
    constexpr auto inf = std::numeric_limits<StorageReal>::infinity();
    auto frame = sample();
    frame.span(kAtom_mass)[3] = std::nextafter(StorageReal{3}, inf);
    EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
    for (auto mass : {StorageReal{0}, StorageReal{-1}, inf, std::numeric_limits<StorageReal>::quiet_NaN()})
    {
        for (int i = 0; i < frame.nlocal(); ++i)
            frame.span(kAtom_mass)[i] = mass;
        EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
    }
}

TEST(ThermalPatch, ThermalPatchRejectsNonfiniteMemberCoordinatesOrVelocities)
{
    for (const auto& key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
    {
        SCOPED_TRACE(key.key);
        auto frame = sample();
        frame.span(key)[0] = std::numeric_limits<StorageReal>::infinity();
        EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
        frame.span(key)[0] = std::numeric_limits<StorageReal>::quiet_NaN();
        EXPECT_THROW((void)thermal_patch(frame), std::invalid_argument);
    }
}

} // namespace
