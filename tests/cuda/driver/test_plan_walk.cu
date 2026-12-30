/// @file tests/cuda/driver/test_plan_walk.cu
/// @brief Unit tests of cuda/driver/plan_walk.cuh: the class
///        `ComponentLifecycle` (`build`, `destroy`, `destroy_all`) and
///        `prepare_forces`. Host code only, no device needed.
#include <gtest/gtest.h>

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/cuda/driver/plan_walk.cuh"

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
    ATV::cuda::ComponentLifecycle<LifecycleProbe> lifecycle;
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
    ATV::cuda::ComponentLifecycle<LifecycleProbe> lifecycle;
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
    ATV::cuda::ComponentLifecycle<LifecycleProbe> lifecycle;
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
    ATV::cuda::ComponentLifecycle<LifecycleProbe> lifecycle;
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

TEST(PlanWalk, PrepareForcesRunsPlacementBeforeNeighborsWithoutIntegration)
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
    ATV::cuda::prepare_forces(plan, [&](const auto& slot, const auto&, bool normal) {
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
