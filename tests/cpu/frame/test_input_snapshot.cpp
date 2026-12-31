/// @file tests/cpu/frame/test_input_snapshot.cpp
/// @brief Unit tests of `cpu::FrameInputSnapshot` (cpu/frame/input_snapshot.h):
///        which Frame edits `changes()` reports as physical input changes
///        since `capture()`.

#include <gtest/gtest.h>

#include <string_view>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/induced_dipole.h"
#include "atomiverse/cpu/frame/input_snapshot.h"
#include "atomiverse/cpu/frame/point_dipole.h"
#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/longrange/ewald_columns.h"
#endif

using namespace ATV;

namespace
{
cpu::Frame inputs()
{
    cpu::Frame frame(3);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_type)[i] = 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = i + .5;
    }
    return frame;
}
} // namespace

TEST(FrameInputSnapshot, ChangesTracksPermanentMomentsAndIgnoresTorque)
{
    auto frame = inputs();
    for (auto key : cpu::kPointMoments)
        frame.block("atoms").insert(key.key, cpu::kMomentColumn);
    for (auto key : cpu::kPointTorques)
        frame.block("atoms").insert(key.key, cpu::kTorqueColumn);
    cpu::FrameInputSnapshot snapshot;
    snapshot.capture(frame, cpu::FrameInputSnapshot::state_input);
    frame.span(cpu::kPointTorques[2])[0] = 3;
    EXPECT_EQ(snapshot.changes(frame, cpu::FrameInputSnapshot::state_input), InputChange::None);
    for (auto key : cpu::kPointMoments)
    {
        frame.span(key)[0] = 3;
        EXPECT_EQ(snapshot.changes(frame, cpu::FrameInputSnapshot::state_input), InputChange::Charge);
        snapshot.capture(frame, cpu::FrameInputSnapshot::state_input);
    }
}

/// Outputs (forces, energy) are ignored; geometry, velocity, charge and cell
/// edits are reported.
TEST(FrameInputSnapshot, ChangesIgnoresOutputsAndReportsNumericalInputs)
{
    auto frame = inputs();
    cpu::FrameInputSnapshot snapshot;
    snapshot.capture(frame, cpu::FrameInputSnapshot::state_input);
    frame.span(kAtom_fx)[0] = 99;
    for (const auto& key : cpu::kAtomInducedDipole)
    {
        frame.block(key.block).insert(key.key, cpu::kInducedDipoleColumn);
        frame.span(key)[0] = 1;
    }
#ifdef ATV_HAS_POTENTIALS
    for (const auto& key : cpu::kAtomEwald)
    {
        frame.block(key.block).insert(key.key, cpu::kEwaldColumn);
        frame.span(key)[0] = 1;
    }
#endif
    frame.meta.get(kEnergy) = -99;
    EXPECT_EQ(snapshot.changes(frame, cpu::FrameInputSnapshot::state_input), InputChange::None);
    frame.span(kAtom_x)[0] += .2;
    frame.span(kAtom_vy)[1] = .1;
    frame.span(kAtom_charge)[2] = .5;
    frame.box = cpu::Box::cubic(15);
    const auto changed = snapshot.changes(frame, cpu::FrameInputSnapshot::state_input);
    EXPECT_TRUE(has_input_change(changed, InputChange::Geometry));
    EXPECT_TRUE(has_input_change(changed, InputChange::Velocity));
    EXPECT_TRUE(has_input_change(changed, InputChange::Charge));
    EXPECT_TRUE(has_input_change(changed, InputChange::Cell));
    EXPECT_FALSE(has_input_change(changed, InputChange::Identity));
}

/// Image flags count as Geometry; type, per-atom stride metadata and nlocal
/// count as Identity.
TEST(FrameInputSnapshot, ChangesReportsIdentityStrideAndImage)
{
    auto frame = inputs();
    cpu::FrameInputSnapshot snapshot;
    snapshot.capture(frame, cpu::FrameInputSnapshot::state_input);
    frame.span(kAtom_image)(0, 1) = 1;
    EXPECT_EQ(snapshot.changes(frame, cpu::FrameInputSnapshot::state_input), InputChange::Geometry);
    snapshot.capture(frame, cpu::FrameInputSnapshot::state_input);
    frame.span(kAtom_type)[0] = 8;
    EXPECT_TRUE(has_input_change(snapshot.changes(frame, cpu::FrameInputSnapshot::state_input), InputChange::Identity));
    snapshot.capture(frame, cpu::FrameInputSnapshot::state_input);
    frame.meta.get(kBondPerAtom) += 1;
    EXPECT_TRUE(has_input_change(snapshot.changes(frame, cpu::FrameInputSnapshot::state_input), InputChange::Identity));
    snapshot.capture(frame, cpu::FrameInputSnapshot::state_input);
    frame.set_nlocal(2);
    EXPECT_TRUE(has_input_change(snapshot.changes(frame, cpu::FrameInputSnapshot::state_input), InputChange::Identity));
}

/// With a column selection, unselected fields and their stride are not
/// compared.
TEST(FrameInputSnapshot, ChangesHonoursColumnSelection)
{
    auto frame = inputs();
    const auto positions = [](std::string_view block, const cpu::ColumnRef& column) {
        return block == "atoms" && column.key == "x";
    };
    cpu::FrameInputSnapshot snapshot;
    snapshot.capture(frame, positions);
    frame.span(kAtom_mass)[0] = 2;
    frame.meta.get(kImproperPerAtom) += 1;
    EXPECT_EQ(snapshot.changes(frame, positions), InputChange::None);
    frame.span(kAtom_x)[0] += .1;
    EXPECT_EQ(snapshot.changes(frame, positions), InputChange::Geometry);
}

TEST(FrameInputSnapshot, ChangesSeparatesSelectedKickInputsFromFixedGeometry)
{
    auto frame = inputs();
    constexpr ColKey<AccReal> load{"nodes", "uz_load", kDynamicFieldId, ColDType::Acc};
    constexpr ColKey<AccReal> speed{"nodes", "vx", kDynamicFieldId, ColDType::Acc};
    constexpr ColKey<AccReal> reference{"nodes", "x", kDynamicFieldId, ColDType::Acc};
    frame.blocks.emplace("nodes", cpu::Block(1));
    for (const auto& key : {load, speed, reference})
        frame.block("nodes").insert(key.key, {.dtype = key.dtype});
    const auto selected = [](std::string_view block, const cpu::ColumnRef& column) {
        return block == "nodes" || (block == "atoms" && column.key == "fx");
    };
    cpu::FrameInputSnapshot snapshot;
    snapshot.capture(frame, selected);
    frame.span(load)[0] = 1;
    EXPECT_EQ(snapshot.changes(frame, selected), InputChange::Geometry);
    snapshot.capture(frame, selected);
    frame.span(kAtom_fx)[0] = 2;
    EXPECT_EQ(snapshot.changes(frame, selected), InputChange::Geometry);
    snapshot.capture(frame, selected);
    frame.span(speed)[0] = 3;
    EXPECT_EQ(snapshot.changes(frame, selected), InputChange::Velocity);
    snapshot.capture(frame, selected);
    frame.span(reference)[0] = 4;
    EXPECT_EQ(snapshot.changes(frame, selected), InputChange::Identity);
}
