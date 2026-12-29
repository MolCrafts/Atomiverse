/// @file tests/core/test_plan.cpp
/// @brief Unit tests of core/plan.h (host side): the class
///        `detail::ComponentLifecycle` (the shared component lifecycle
///        ledger: `build`, `destroy`, `destroy_all`) and
///        `Plan::prepare_forces` (the MD initial-force preparation schedule
///        used by the CUDA backend). `PlanBuilder` is tested in test_plan.cu.
#include <gtest/gtest.h>

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/plan.h"
#include "atomiverse/core/stage.h"

namespace
{
struct LifecycleProbe
{
    int id;
    // NOLINTNEXTLINE(modernize-use-string-view): the interface of a component returns a string
    [[nodiscard]] static std::string name() { return "probe"; }
};

ATV::Plan<LifecycleProbe> lifecycle_plan(std::initializer_list<LifecycleProbe*> components)
{
    ATV::Plan<LifecycleProbe> plan;
    for (auto* component : components)
    {
        ATV::StageSlot<LifecycleProbe> slot{};
        slot.ops.push_back({component});
        plan.slots.push_back(std::move(slot));
    }
    return plan;
}
} // namespace

TEST(ComponentLifecycle, BuildBuildsEachSharedInstanceOnce)
{
    LifecycleProbe a{1};
    LifecycleProbe b{2};
    auto plan = lifecycle_plan({&a, &b, &a});
    ATV::detail::ComponentLifecycle<LifecycleProbe> lifecycle;
    std::vector<int> events;
    auto destroy = [&](LifecycleProbe& c) { events.push_back(-c.id); };
    lifecycle.build(plan, [&](LifecycleProbe& c) { events.push_back(c.id); }, destroy);
    EXPECT_EQ(events, (std::vector<int>{1, 2}));
    lifecycle.destroy_all(destroy);
}

TEST(ComponentLifecycle, DestroyAllReleasesEachInstanceOnceInReverseOrder)
{
    LifecycleProbe a{1};
    LifecycleProbe b{2};
    auto plan = lifecycle_plan({&a, &b, &a});
    ATV::detail::ComponentLifecycle<LifecycleProbe> lifecycle;
    std::vector<int> events;
    auto destroy = [&](LifecycleProbe& c) { events.push_back(-c.id); };
    lifecycle.build(plan, [&](LifecycleProbe& c) { events.push_back(c.id); }, destroy);
    lifecycle.destroy_all(destroy);
    EXPECT_EQ(events, (std::vector<int>{1, 2, -2, -1}));
    lifecycle.destroy_all(destroy);
    EXPECT_EQ(events.size(), 4u);
}

TEST(ComponentLifecycle, BuildRollsBackFailedBuildAndAllowsRetry)
{
    LifecycleProbe a{1};
    LifecycleProbe b{2};
    auto plan = lifecycle_plan({&a, &b, &a});
    ATV::detail::ComponentLifecycle<LifecycleProbe> lifecycle;
    std::vector<int> events;
    bool fail = true;
    auto build = [&](LifecycleProbe& c) {
        events.push_back(c.id);
        if (fail && c.id == 2)
            throw std::runtime_error("partial build");
    };
    auto destroy = [&](LifecycleProbe& c) { events.push_back(-c.id); };
    EXPECT_THROW(lifecycle.build(plan, build, destroy), std::runtime_error);
    EXPECT_EQ(events, (std::vector<int>{1, 2, -2, -1}));
    fail = false;
    events.clear();
    lifecycle.build(plan, build, destroy);
    lifecycle.destroy_all(destroy);
    EXPECT_EQ(events, (std::vector<int>{1, 2, -2, -1}));
}

TEST(ComponentLifecycle, DestroyReleasesSharedInstanceWithItsLastPlan)
{
    LifecycleProbe a{1};
    LifecycleProbe b{2};
    auto outer = lifecycle_plan({&a});
    auto inner = lifecycle_plan({&a, &b, &b});
    ATV::detail::ComponentLifecycle<LifecycleProbe> lifecycle;
    std::vector<int> events;
    auto build = [&](LifecycleProbe& c) { events.push_back(c.id); };
    auto destroy = [&](LifecycleProbe& c) { events.push_back(-c.id); };
    lifecycle.build(outer, build, destroy);
    lifecycle.build(inner, build, destroy);
    lifecycle.destroy(inner, destroy);
    EXPECT_EQ(events, (std::vector<int>{1, 2, -2}));
    lifecycle.destroy(outer, destroy);
    EXPECT_EQ(events, (std::vector<int>{1, 2, -2, -1}));
}

TEST(Plan, PrepareForcesRunsPlacementBeforeNeighborsWithoutIntegration)
{
    LifecycleProbe probe{1};
    ATV::Plan<LifecycleProbe> plan;
    plan.kind = ATV::PhaseKind::MD;
    plan.slots.resize(ATV::slot_count<ATV::md::Phase>());
    for (int p = 0; p < static_cast<int>(plan.slots.size()); ++p)
    {
        plan.slots[p].phase = p;
        plan.slots[p].ops.push_back({&probe});
    }
    std::vector<int> phases;
    std::vector<int> normal_launches;
    plan.prepare_forces([](int) {},
                        [&](const auto& slot, const auto&, bool normal) {
                            phases.push_back(slot.phase);
                            if (normal)
                                normal_launches.push_back(slot.phase);
                        });
    EXPECT_EQ(phases.front(), ATV::slot_of(ATV::md::Phase::post_integrate));
    EXPECT_EQ(phases.back(), ATV::slot_of(ATV::md::Phase::end_of_step));
    EXPECT_EQ(std::count(phases.begin(), phases.end(), ATV::slot_of(ATV::md::Phase::initial_integrate)), 0);
    EXPECT_EQ(std::count(phases.begin(), phases.end(), ATV::slot_of(ATV::md::Phase::final_integrate)), 0);
    EXPECT_EQ(normal_launches, (std::vector<int>{ATV::slot_of(ATV::md::Phase::force)}));
}

TEST(Plan, PhaseNameReturnsStampedNameOrSlotIndex)
{
    ATV::Plan<LifecycleProbe> plan;
    plan.phase_names = phase_names(ATV::md::Phase{}); // ADL: md::phase_names
    EXPECT_EQ(plan.phase_name(ATV::slot_of(ATV::md::Phase::force)), "force");
    EXPECT_EQ(plan.phase_name(-1), "-1");
    const int past_the_end = static_cast<int>(plan.phase_names.size());
    EXPECT_EQ(plan.phase_name(past_the_end), std::to_string(past_the_end));
}

TEST(Plan, NodeNameIsLowerCaseWorkflowKind)
{
    ATV::Plan<LifecycleProbe> plan;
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
