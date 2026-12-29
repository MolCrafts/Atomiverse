/// @file tests/core/test_plan.cu
/// @brief Unit tests of core/plan.h: the class `PlanBuilder` (`add`,
///        `build`), instantiated on `cuda::Component` (host-only: no CUDA API
///        call). The rest of plan.h is tested in test_plan.cpp.
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/core/plan.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"

using namespace ATV;

// Dummy component for testing

namespace
{
class DummyComponent : public cuda::Component
{
  public:
    explicit DummyComponent(std::string n) : name_(std::move(n)) {}

    [[nodiscard]] std::string name() const override { return name_; }
    void launch(const cuda::LaunchContext& /*ctx*/) override {}

  private:
    std::string name_;
};
} // namespace

TEST(PlanBuilder, BuildPlacesOperationInItsSlotOnHost)
{
    // Plan builds on host with no CUDA API calls.
    DummyComponent comp("test");
    PlanBuilder<cuda::Component> builder;
    builder.add({0, 0, &comp});
    auto plan = builder.build(ATV::slot_count<md::Phase>());

    EXPECT_EQ(plan.slots.size(), ATV::slot_of(md::Phase::COUNT));
    EXPECT_EQ(plan.slots[0].ops.size(), 1u);
    EXPECT_EQ(plan.slots[0].ops[0].component->name(), "test");
}

TEST(PlanBuilder, BuildOrdersOperationsOfOneSlotByOrder)
{
    DummyComponent b("B");
    DummyComponent a("A");

    PlanBuilder<cuda::Component> builder;
    int force = ATV::slot_of(md::Phase::force);
    builder.add({force, 10, &b});
    builder.add({force, 1, &a});

    auto plan = builder.build(ATV::slot_count<md::Phase>());
    auto& slot = plan.slots[force];
    ASSERT_EQ(slot.ops.size(), 2u);
    EXPECT_EQ(slot.ops[0].component->name(), "A");
    EXPECT_EQ(slot.ops[1].component->name(), "B");
}

TEST(PlanBuilder, BuildRejectsOutOfRangeSlot)
{
    DummyComponent comp("bad");
    PlanBuilder<cuda::Component> builder;
    builder.add({999, 0, &comp});
    EXPECT_THROW(builder.build(ATV::slot_count<md::Phase>()), std::runtime_error);
}
