/// @file tests/cpu/multiscale/internal/test_embedded_fields.cpp
/// @brief One insulated brick, four thermal atoms and one spectator.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "atomiverse/cpu/finite_element/brick_mesh.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"
#include "atomiverse/cpu/multiscale/internal/embedded_fields.h"
#include "atomiverse/cpu/multiscale/internal/thermal_patch.h"
#include "atomiverse/cpu/multiscale/static_continuum_tie.h"
#include "atomiverse/cpu/units/frame.h"

namespace
{
using namespace ATV;
using cpu::multiscale::internal::EmbeddedFields;
using cpu::multiscale::internal::kAtomThermal;
namespace fem = cpu::fem;
constexpr auto heat = fem::Conduction::kUnknowns[0];
constexpr bool narrow = !std::is_same_v<StorageReal, double> || !std::is_same_v<WorkReal, double>;
constexpr auto last = std::numeric_limits<TagInt>::max();
constexpr std::array<TagInt, 5> tags{last, 2, 15, 0, 6};

cpu::Frame sample()
{
    cpu::Frame frame(5);
    units::annotate(frame, "electronic");
    frame.block("atoms").insert("thermal", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate});
    for (int i = 0; i < 5; ++i)
    {
        frame.span(kAtom_tag)[i] = tags[i];
        frame.span(kAtomThermal)[i] = static_cast<int>(i != 1);
        frame.span(kAtom_atomic_number)[i] = 29;
        frame.span(kAtom_type)[i] = 2;
        frame.span(kAtom_mass)[i] = 8;
        frame.span(kAtom_x)[i] = i;
    }
    frame.span(kAtom_vx)[1] = .5;
    fem::add_brick_mesh(frame, fem::LinearHexahedron{}, {1, 1, 1}, {0, 0, 0}, {4, 4, 4});
    auto& nodes = frame.block("nodes");
    const auto insert = [&](const auto& key) { nodes.insert(key.key, {.dtype = key.dtype}); };
    for (const auto& field : fem::Elasticity::kUnknowns)
    {
        insert(field.value);
        insert(field.held);
        insert(field.load);
        for (int i = 0; i < 4; ++i)
            frame.span(field.held)[i] = 1;
    }
    for (const auto& key : cpu::kNodeVelocity)
        insert(key);
    insert(heat.value);
    insert(heat.held);
    insert(heat.load);
    for (int i = 0; i < 8; ++i)
        frame.span(heat.value)[i] = 200;
    return frame;
}

TEST(EmbeddedFields, ConstructorBindsAllOwnedAtomsInNativeTagOrder)
{
    auto frame = sample();
    if constexpr (narrow)
    {
        EXPECT_THROW((void)EmbeddedFields(frame), std::invalid_argument);
        return;
    }
    frame.set_capacity(7);
    frame.span(kAtom_x)[6] = std::numeric_limits<StorageReal>::quiet_NaN();
    const EmbeddedFields fields(frame);
    constexpr std::array<TagInt, 5> sorted{0, 2, 6, 15, last};
    EXPECT_TRUE(std::ranges::equal(fields.tags(), sorted));
    EXPECT_TRUE(std::ranges::equal(fields.patch(), std::array{0, 2, 3, 4}));
    EXPECT_EQ(fields.held(), 4U);
    EXPECT_EQ(fields.atomic_number(), 29);
    EXPECT_EQ(fields.mass(), 8.);
    EXPECT_EQ(fields.initial().positions.front().x(), 3.);
    EXPECT_EQ(fields.initial().positions.back().x(), 0.);
    EXPECT_EQ(fields.initial().velocities[1].x(), .5);
    EXPECT_EQ(fields.surface().nodes.size(), 8U);
    EXPECT_EQ(fields.surface().cells.size(), 1U);
}

TEST(EmbeddedFields, ConstructorRejectsIncompleteIdentityAndInconsistentPlaceholders)
{
    const auto reject = [](const auto& change) {
        auto frame = sample();
        change(frame);
        EXPECT_THROW((void)EmbeddedFields(frame), std::invalid_argument);
    };
    reject([](auto& f) { f.block("atoms").mark_unset("type"); });
    reject([](auto& f) { f.block("atoms").erase("atomic_number"); });
    reject([](auto& f) { f.span(kAtom_atomic_number)[1] = 0; });
    reject([](auto& f) { f.span(kAtom_mass)[1] = 7; });
    reject([](auto& f) { f.span(kAtom_tag)[1] = last; });
    reject([](auto& f) { f.span(kAtom_fx)[1] = 2; });
    reject([](auto& f) { f.block("atoms").restride("fy", 2); });
    reject([](auto& f) {
        f.block("atoms").erase("fz");
        f.block("atoms").insert("fz", {ColDType::Acc, 1, ColGroup::Core, 0, kColMigrate, kAtom_fz.wire_id});
    });
    reject([](auto& f) {
        f.block("nodes").erase("temperature_load");
        f.block("nodes").insert("temperature_load", {ColDType::Acc, 1, ColGroup::Core, 0, 0, kAtom_fz.wire_id});
    });
    reject([](auto& f) { f.span(kAtom_vy)[1] = std::numeric_limits<StorageReal>::infinity(); });
    reject([](auto& f) { f.meta.get(kKinetic) = 1; });
    reject([](auto& f) { f.meta.get(kEnergyPair) = 1; });
    reject([](auto& f) { f.meta.insert(kPointEnergies[0], 1.); });
    reject([](auto& f) { f.meta.insert(cpu::kStoredEnergy, 42.); });
    reject([](auto& f) { f.meta.insert(kEwaldGroupForce, MetaF64x3{2., 0., 0.}); });
    reject([](auto& f) { f.meta.insert(kScfQuadrupoleRaw, MetaF64x9{1.}); });
    for (auto key : {cpu::kNodeReaction[0], cpu::kNodeTieForce[2]})
        reject([&](auto& f) { f.block("nodes").insert(key.key, {.dtype = key.dtype}); });
    reject([](auto& f) { f.meta.get(kStep) = 1; });
    reject([](auto& f) { f.meta.get(kNLocal) = std::numeric_limits<BigInt>::max(); });
    reject([](auto& f) { f.meta.get(kNGhost) = 1; });
    reject([](auto& f) { units::annotate(f, "metal"); });
    reject([](auto& f) { f.span(cpu::kNodeVelocity[1])[7] = 1; });
    reject([](auto& f) { f.span(fem::Elasticity::kUnknowns[0].held)[3] = 0; });
    reject([](auto& f) {
        for (const auto& field : fem::Elasticity::kUnknowns)
            f.span(field.held)[1] = 0;
    });
}

TEST(EmbeddedFields, CheckRejectsAChangedStartEvenOutsideTheThermalPatch)
{
    auto frame = sample();
    if constexpr (narrow)
    {
        EXPECT_THROW((void)EmbeddedFields(frame), std::invalid_argument);
        return;
    }
    const EmbeddedFields fields(frame);
    const auto& original = fields.initial();
    const auto copy = frame;
    EXPECT_THROW(fields.check(copy, original), std::invalid_argument);
    const auto reject = [&](const auto& change) {
        change(frame);
        EXPECT_THROW(fields.check(frame, original), std::invalid_argument);
        frame = copy;
        EXPECT_NO_THROW(fields.check(frame, original));
    };
    reject([](auto& f) { f.span(kAtom_x)[1] += 1; });
    reject([](auto& f) { f.span(kAtom_y)[1] = -0.; });
    reject([](auto& f) { f.span(kAtom_tag)[1] = 3; });
    reject([](auto& f) { f.span(kAtomThermal)[1] = 1; });
    reject([](auto& f) { f.span(kAtom_type)[1] = 3; });
    reject([](auto& f) { f.span(fem::kNodePosition[1])[0] += .5; });
    reject([](auto& f) { f.span(fem::Elasticity::kUnknowns[1].load)[0] = 1; });
    reject([](auto& f) { f.span(heat.value)[5] += 1; });
    reject([](auto& f) { f.box = cpu::Box(Mat3::cubic(40), {false, false, false}); });
}

TEST(EmbeddedFields, PublishFollowsMigratingRowsAndRecomputesTheAtomicKineticTensor)
{
    auto frame = sample();
    if constexpr (narrow)
    {
        EXPECT_THROW((void)EmbeddedFields(frame), std::invalid_argument);
        return;
    }
    const EmbeddedFields fields(frame);
    auto start = fields.initial();
    start.displacement[4] = {1, 2, 3};
    start.node_velocity[4] = {10, 0, 0};
    start.temperatures[7] = 310;
    start.forces[0] = {4, 5, 6};
    fields.publish(frame, fields.initial(), start);
    const double scale = units::UnitSystem::electronic().kinetic_energy.scale();
    // Only the spectator moves. With m=8 and vx=1/2, its kinetic energy is one mass conversion.
    EXPECT_DOUBLE_EQ(frame.meta.get(kKinetic), scale);
    EXPECT_EQ(frame.span(kAtom_fy)[3], 5);
    EXPECT_EQ(frame.span(heat.value)[7], 310);
    EXPECT_EQ(frame.span(cpu::kNodeVelocity[0])[4], 10);
    EXPECT_EQ(frame.span(fem::Elasticity::kUnknowns[2].value)[4], 3);
    auto next = start;
    next.step = 1;
    next.positions[0].x() = 9;
    next.velocities[1] = {.25, -.5, .75};
    next.forces[4].z() = -5;
    constexpr std::array<TagInt, 5> reordered{0, 15, 6, last, 2};
    ASSERT_TRUE(frame.restore_import_order(reordered.data(), 5));
    frame.release_tag_index();
    fields.publish(frame, start, next);
    EXPECT_EQ(frame.span(kAtom_x)[0], 9);
    EXPECT_EQ(frame.span(kAtom_fz)[3], -5);
    EXPECT_EQ(frame.span(kAtom_vz)[4], .75);
    EXPECT_EQ(frame.meta.get(kStep), 1);
    // 8 (1,-2,3)(1,-2,3)^T / 16, in xx yy zz xy xz yz order.
    constexpr MetaF64x6 analytic{.5, 2, 4.5, -1, 1.5, -3};
    for (int i = 0; i < 6; ++i)
        EXPECT_DOUBLE_EQ(frame.meta.get(kStressKinetic)[i], scale * analytic[i]);
    EXPECT_DOUBLE_EQ(frame.meta.get(kKinetic), 3.5 * scale);
    EXPECT_NO_THROW(fields.check(frame, next));
    EXPECT_THROW(fields.publish(frame, start, next), std::invalid_argument);
    frame.meta.get(kStressKinetic)[5] += 1;
    EXPECT_THROW(fields.check(frame, next), std::invalid_argument);
}

TEST(EmbeddedFields, PublishRejectsInvalidOutputAndMissingDestinationsBeforeAnyStore)
{
    auto frame = sample();
    if constexpr (narrow)
    {
        EXPECT_THROW((void)EmbeddedFields(frame), std::invalid_argument);
        return;
    }
    frame.meta.insert(cpu::kStoredEnergy, 0.);
    frame.meta.insert(kEwaldGroupForce, MetaF64x3{});
    const EmbeddedFields fields(frame);
    const auto& original = fields.initial();
    auto start = original;
    start.forces[0].x() = 17;
    const auto reject = [&](const auto& change) {
        auto bad = start;
        change(bad);
        EXPECT_THROW(fields.publish(frame, original, bad), std::invalid_argument);
        EXPECT_NO_THROW(fields.check(frame, original));
    };
    reject([](auto& s) { s.temperatures.back() = -1; });
    reject([](auto& s) { s.step = 1; });
    reject([](auto& s) { s.forces.pop_back(); });
    reject([](auto& s) { s.node_velocity.back().x() = std::numeric_limits<double>::quiet_NaN(); });
    reject([](auto& s) { s.displacement.front().x() = .25; });
    reject([](auto& s) { s.velocities.front().x() = .25; });
    auto& nodes = frame.block("nodes");
    nodes.mark_unset("temperature");
    EXPECT_THROW(fields.publish(frame, original, start), std::invalid_argument);
    EXPECT_TRUE(nodes.unset("temperature"));
    EXPECT_EQ(frame.span(kAtom_fx)[3], 0);
    EXPECT_EQ(frame.meta.get(kKinetic), 0);
    frame.span(heat.value)[0] = 200;
    fields.publish(frame, original, start);
    auto next = start;
    next.step = 1;
    next.velocities[1].z() = std::numeric_limits<double>::max();
    EXPECT_THROW(fields.publish(frame, start, next), std::invalid_argument);
    EXPECT_NO_THROW(fields.check(frame, start));
    next.velocities[1].z() = -3;
    frame.meta.get(cpu::kStoredEnergy) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(fields.publish(frame, start, next), std::invalid_argument);
    frame.meta.get(cpu::kStoredEnergy) = 0;
    frame.meta.get(kEwaldGroupForce)[2] = -1;
    EXPECT_THROW(fields.publish(frame, start, next), std::invalid_argument);
    frame.meta.get(kEwaldGroupForce)[2] = 0;
    EXPECT_NO_THROW(fields.check(frame, start));
    fields.publish(frame, start, next);
    EXPECT_NO_THROW(fields.check(frame, next));
}
} // namespace
