/// @file tests/cuda/driver/test_backend_traits.cu
/// @brief Unit tests of `backend_traits<cuda::device_tag>`
///        (cuda/driver/backend_traits.cuh): the nested-driver slot built by
///        `nested_slot` forwards the node's capabilities and input-change
///        hooks, and on `launch()` ANDs the parent's force / stress request
///        into the nested loop, then restores the caller's request channel
///        and loop services (also when the nested loop throws), and counts
///        the nested iterations on the running profile site.
///
/// The suite is `BackendTraits`: the struct is the explicit specialization
/// `backend_traits<cuda::device_tag>`, which has no plain class name of its
/// own. These probes launch no kernels (the profile test creates events).

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string>

#include "atomiverse/core/profile.h"
#include "atomiverse/cuda/device/event_ring.cuh"
#include "atomiverse/cuda/driver/backend_traits.cuh"

using namespace ATV;

namespace
{

class RequestProbe : public cuda::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "request_probe"; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        observed = {nullptr, ctx.forces_requested, ctx.stress_requested, ctx.initializing_forces, ctx.trial_evaluation};
        ++calls;
        if (fail)
            throw std::runtime_error("injected dispatch failure");
    }
    cuda::ExecServices observed{};
    int calls = 0;
    bool fail = false;
};

class RequestNode : public cuda::DriverNode
{
  public:
    [[nodiscard]] bool provides_energy() const { return energy; }
    [[nodiscard]] bool provides_force() const { return force; }
    [[nodiscard]] bool provides_system_stress() const { return stress; }
    [[nodiscard]] bool requires_system_stress() const { return stress_required; }
    void build_on(cuda::Context& /*ctx*/, cuda::Frame& /*frame*/) override {}
    void destroy_on(cuda::Context& /*ctx*/, cuda::Frame& /*frame*/) override {}
    BigInt run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, BigInt budget) override
    {
        runtime = &ctx;
        device_frame = &frame;
        seen_budget = budget;
        seen = ctx.exec;
        probe.launch({ctx, frame, 0, 0});
        // A child owns its loop; even an exceptional exit must not leave the
        // parent pointing to child state or carrying narrowed requests.
        ctx.loop = {&status, &metrics};
        ctx.exec = {nullptr, false, false, true, true};
        if (fail)
            throw std::runtime_error("injected nested failure");
        return iterations;
    }
    bool energy = true, force = true, stress = true, stress_required = false;
    bool fail = false;
    int iterations = 1;
    cuda::Context* runtime = nullptr;
    cuda::Frame* device_frame = nullptr;
    BigInt seen_budget = 0;
    cuda::ExecServices seen{};
    RequestProbe probe;
    IterationStatus status;
    ConvergenceMetrics metrics;
};

class InputNode : public cuda::DriverNode
{
  public:
    void build_on(cuda::Context& /*ctx*/, cuda::Frame& /*frame*/) override {}
    void destroy_on(cuda::Context& /*ctx*/, cuda::Frame& /*frame*/) override {}
    BigInt run_nested_erased(cuda::Context& /*ctx*/, cuda::Frame& /*frame*/, BigInt /*budget*/) override { return 0; }
    [[nodiscard]] bool supports_input_changes(InputChange changes) const override
    {
        return !has_input_change(changes, InputChange::Charge);
    }
    void invalidate_inputs(InputChange changes, cuda::Context& ctx, cuda::Frame& frame) override
    {
        seen = changes;
        runtime = &ctx;
        device = &frame;
        ++invalidations;
    }
    InputChange seen = InputChange::None;
    cuda::Context* runtime = nullptr;
    cuda::Frame* device = nullptr;
    int invalidations = 0;
};

} // namespace

TEST(BackendTraits, NestedSlotForwardsLiveNodeCapabilities)
{
    RequestNode node;
    auto slot = backend_traits<cuda::device_tag>::nested_slot(std::unique_ptr<RequestNode>{}, &node, 1, true, true);
    EXPECT_TRUE(slot->provides_energy());
    EXPECT_TRUE(slot->provides_force());
    EXPECT_TRUE(slot->provides_system_stress());
    EXPECT_FALSE(slot->requires_system_stress());
    node.energy = node.force = node.stress = false;
    node.stress_required = true;
    EXPECT_FALSE(slot->provides_energy());
    EXPECT_FALSE(slot->provides_force());
    EXPECT_FALSE(slot->provides_system_stress());
    EXPECT_TRUE(slot->requires_system_stress());
}

TEST(BackendTraits, NestedSlotForwardsInputPreflightAndInvalidation)
{
    InputNode node;
    auto slot = backend_traits<cuda::device_tag>::nested_slot(std::unique_ptr<InputNode>{}, &node, -1, false, false);
    cuda::Context ctx;
    cuda::Frame frame;
    EXPECT_FALSE(slot->supports_input_changes(InputChange::Charge));
    EXPECT_TRUE(slot->supports_input_changes(InputChange::Identity));
    slot->invalidate_inputs(InputChange::Identity, {ctx, frame});
    EXPECT_EQ(node.invalidations, 1);
    EXPECT_EQ(node.seen, InputChange::Identity);
    EXPECT_EQ(node.runtime, &ctx);
    EXPECT_EQ(node.device, &frame);
}

TEST(BackendTraits, NestedSlotLaunchPropagatesRequestsAndRestoresParent)
{
    cuda::Context runtime;
    cuda::Frame frame;
    IterationStatus parent_status;
    ConvergenceMetrics parent_metrics;
    runtime.loop = {&parent_status, &parent_metrics};
    RequestNode node;
    auto slot = backend_traits<cuda::device_tag>::nested_slot(std::unique_ptr<RequestNode>{}, &node, 7, true, true);
    cuda::LaunchContext launch{runtime, frame, 0, 2};
    launch.forces_requested = false;
    launch.stress_requested = false;
    launch.initializing_forces = true;
    launch.trial_evaluation = true;
    slot->launch(launch);
    EXPECT_EQ(node.runtime, &runtime);
    EXPECT_EQ(node.device_frame, &frame);
    EXPECT_EQ(node.seen_budget, 7);
    EXPECT_FALSE(node.probe.observed.forces_requested);
    EXPECT_FALSE(node.probe.observed.stress_requested);
    EXPECT_TRUE(node.probe.observed.initializing_forces);
    EXPECT_TRUE(node.probe.observed.trial_evaluation);
    EXPECT_TRUE(runtime.exec.forces_requested);
    EXPECT_TRUE(runtime.exec.stress_requested);
    EXPECT_FALSE(runtime.exec.initializing_forces);
    EXPECT_FALSE(runtime.exec.trial_evaluation);
    EXPECT_EQ(runtime.loop.status, &parent_status);
    EXPECT_EQ(runtime.loop.metrics, &parent_metrics);
}

TEST(BackendTraits, NestedSlotLaunchCountsIterationsOnRunningSite)
{
    Profile profile{"cuda", "cuda_event"};
    profile.set_level(ProfileLevel::components);
    const SiteId site =
        profile.register_site(ProfileKey{"md", "force", ProfileCategory::electronic, "nested_driver", ""});
    cuda::EventRing ring(4);
    ring.init(profile);
    cuda::Context runtime;
    runtime.profile = &ring;
    cuda::Frame frame;
    RequestNode node;
    node.iterations = 6;
    auto slot = backend_traits<cuda::device_tag>::nested_slot(std::unique_ptr<RequestNode>{}, &node, 7, true, true);
    profile.set_active(site); // the Backend marks the launch in flight
    slot->launch({runtime, frame, 0, 0});
    slot->launch({runtime, frame, 0, 1});
    EXPECT_EQ(profile.metrics(site)[static_cast<std::size_t>(Metric::iterations)], 12u);
}

TEST(BackendTraits, NestedSlotLaunchCannotWidenParentRequests)
{
    cuda::Context runtime;
    cuda::Frame frame;
    runtime.exec = {nullptr, false, false, true, true};
    RequestNode node;
    auto slot = backend_traits<cuda::device_tag>::nested_slot(std::unique_ptr<RequestNode>{}, &node, 1, true, true);
    cuda::LaunchContext launch{runtime, frame, 0, 0};
    launch.forces_requested = true;
    launch.stress_requested = true;
    launch.initializing_forces = false;
    launch.trial_evaluation = false;
    slot->launch(launch);
    EXPECT_FALSE(node.seen.forces_requested);
    EXPECT_FALSE(node.seen.stress_requested);
    EXPECT_TRUE(node.seen.initializing_forces);
    EXPECT_TRUE(node.seen.trial_evaluation);
}

TEST(BackendTraits, NestedSlotLaunchRestoresParentAfterFailure)
{
    cuda::Context runtime;
    cuda::Frame frame;
    IterationStatus parent_status;
    ConvergenceMetrics parent_metrics;
    runtime.loop = {&parent_status, &parent_metrics};
    RequestNode node;
    auto slot = backend_traits<cuda::device_tag>::nested_slot(std::unique_ptr<RequestNode>{}, &node, 1, true, true);
    node.fail = true;
    EXPECT_THROW(slot->launch({runtime, frame, 0, 0}), std::runtime_error);
    EXPECT_EQ(runtime.loop.status, &parent_status);
    EXPECT_EQ(runtime.loop.metrics, &parent_metrics);
    EXPECT_TRUE(runtime.exec.forces_requested);
    EXPECT_TRUE(runtime.exec.stress_requested);
    EXPECT_FALSE(runtime.exec.initializing_forces);
    EXPECT_FALSE(runtime.exec.trial_evaluation);
    node.fail = false;
    EXPECT_NO_THROW(slot->launch({runtime, frame, 0, 0}));
    EXPECT_TRUE(node.seen.forces_requested);
    EXPECT_TRUE(node.seen.stress_requested);
    EXPECT_FALSE(node.seen.initializing_forces);
    EXPECT_FALSE(node.seen.trial_evaluation);
}

TEST(BackendTraits, NestedSlotLaunchAndsStressVetoAndRestoresParent)
{
    cuda::Context runtime;
    cuda::Frame frame;
    RequestNode node;
    node.stress = false;
    auto slot = backend_traits<cuda::device_tag>::nested_slot(std::unique_ptr<RequestNode>{}, &node, 1, true, true);
    node.fail = true;
    EXPECT_THROW(slot->launch({runtime, frame, 0, 0}), std::runtime_error);
    EXPECT_TRUE(node.seen.forces_requested);
    EXPECT_FALSE(node.seen.stress_requested);
    EXPECT_TRUE(runtime.exec.forces_requested);
    EXPECT_TRUE(runtime.exec.stress_requested);
    node.fail = false;
    EXPECT_NO_THROW(slot->launch({runtime, frame, 0, 0}));
    EXPECT_TRUE(node.seen.forces_requested);
    EXPECT_FALSE(node.seen.stress_requested);
    EXPECT_TRUE(runtime.exec.stress_requested);
    node.stress = true;
    slot->launch({runtime, frame, 0, 0});
    EXPECT_TRUE(node.seen.stress_requested);
}
