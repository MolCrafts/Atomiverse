/// @file tests/core/test_plan.cpp
/// @brief Unit tests of core/plan.h (host side): the names of `Plan`.
///        `PlanBuilder` is tested in test_plan.cu.
#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "atomiverse/core/plan.h"
#include "atomiverse/core/stage.h"

namespace
{
struct NoComponent
{
};
} // namespace

TEST(Plan, PhaseNameReturnsStampedNameOrSlotIndex)
{
    ATV::Plan<NoComponent> plan;
    plan.phase_names = phase_names(ATV::md::Phase{}); // ADL: md::phase_names
    EXPECT_EQ(plan.phase_name(ATV::slot_of(ATV::md::Phase::force)), "force");
    EXPECT_EQ(plan.phase_name(-1), "-1");
    const int past_the_end = static_cast<int>(plan.phase_names.size());
    EXPECT_EQ(plan.phase_name(past_the_end), std::to_string(past_the_end));
}

TEST(Plan, NodeNameIsLowerCaseWorkflowKind)
{
    ATV::Plan<NoComponent> plan;
    plan.kind = ATV::PhaseKind::MD;
    EXPECT_EQ(plan.node_name(), "md");
    plan.kind = ATV::PhaseKind::Evaluate;
    EXPECT_EQ(plan.node_name(), "evaluate");
}

TEST(PlanBuilder, BuildSnapshotsForceRevisionForPlanEquality)
{
    struct Probe
    {
        std::uint64_t revision = 0;
        // NOLINTNEXTLINE(modernize-use-string-view): the interface of a component returns a string
        [[nodiscard]] static std::string name() { return "probe"; }
        [[nodiscard]] ATV::Scheduling scheduling() const { return ATV::Scheduling::blocking; }
        [[nodiscard]] int frequency() const { return 0; }
        [[nodiscard]] std::uint64_t force_revision() const { return revision; }
    } probe;
    ATV::PlanBuilder<Probe> builder;
    builder.add({0, 0, &probe});
    const auto initial = builder.build(1);
    EXPECT_EQ(initial, builder.build(1));
    ++probe.revision;
    const auto changed = builder.build(1);
    EXPECT_NE(initial, changed);
    EXPECT_EQ(changed, builder.build(1));
}
