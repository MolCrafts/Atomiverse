/// @file tests/cpu/component/test_component.cpp
/// @brief Unit tests of cpu/component/component.h: the defaults of the
///        `Component` capability probes, the `LaunchContext` defaults, and the
///        copy semantics of `ComponentLifetime`.

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/frame/frame.h"

#include "cpu/component/component_test_helpers.h"

#ifdef ATV_HAS_MD
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/dynamics/md.h"

#include "cpu/driver/driver_test_helpers.h"
#endif

using namespace ATV;

namespace {

using PlainComponent = atv_test::component::ProbeStub<cpu::Component>;

#ifdef ATV_HAS_MD
/// Observer that records destroy() into a counter it does not own.
class DestroyCounter : public cpu::Component {
  public:
    explicit DestroyCounter(int& destroys) : destroys_(destroys) {}
    std::string name() const override { return "destroy_counter"; }
    void launch(const cpu::LaunchContext&) override {}
    void destroy(const cpu::DestroyContext&) override { ++destroys_; }

  private:
    int& destroys_;
};
#endif

} // namespace

// ── Component: capability probes default to "not provided" ─────────────────

TEST(Component, ProvidesEnergyDefaultsFalse) {
    EXPECT_FALSE(PlainComponent{}.provides_energy());
}

TEST(Component, ProvidesForceDefaultsFalse) {
    EXPECT_FALSE(PlainComponent{}.provides_force());
}

TEST(Component, ProvidesHessianDefaultsFalse) {
    EXPECT_FALSE(PlainComponent{}.provides_hessian());
}

TEST(Component, UpdatesOwnedChargesDefaultsFalse) {
    EXPECT_FALSE(PlainComponent{}.updates_owned_charges());
}

TEST(Component, RequiresSystemStressDefaultsFalse) {
    EXPECT_FALSE(PlainComponent{}.requires_system_stress());
}

TEST(Component, ProvidesSystemStressDefaultsFalse) {
    EXPECT_FALSE(PlainComponent{}.provides_system_stress());
}

/// The neighbor contract is opt-in.
TEST(Component, AsNeighborConsumerDefaultsToNull) {
    PlainComponent c;
    EXPECT_EQ(c.as_neighbor_consumer(), nullptr);
}

TEST(Component, AsNeighborProviderDefaultsToNull) {
    PlainComponent c;
    EXPECT_EQ(c.as_neighbor_provider(), nullptr);
}

// ── LaunchContext ──────────────────────────────────────────────────────────

/// A force consumer never told otherwise keeps assembling forces.
TEST(LaunchContext, ConstructorRequestsForcesByDefault) {
    cpu::Frame frame(1);
    cpu::Context runtime_ctx;
    const cpu::LaunchContext lc{runtime_ctx, frame, /*stage=*/0, /*step=*/0};
    EXPECT_TRUE(lc.forces_requested);
}

// ── ComponentLifetime ──────────────────────────────────────────────────────

#ifdef ATV_HAS_MD
/// A copy gets a fresh alive flag: destroying a copy does not mark the
/// borrowed original dead, and the Runtime still destroys the original once.
TEST(ComponentLifetime, CopyConstructorGivesCopyItsOwnFlag) {
    int destroys = 0;
    atv_test::StubIntegrator integ;
    atv_test::StubProbeForce force;
    auto frame = atv_test::make_trivial_frame();
    DestroyCounter original(destroys);
    {
        ATV::cpu::md::MD md;
        auto copy = std::make_unique<DestroyCounter>(original);
        md.on(ATV::md::Phase::initial_integrate).add_ref(integ);
        md.on(ATV::md::Phase::force).add_ref(force);
        md.on(ATV::md::Phase::end_of_step).add_ref(original);
        md.build();
        md.run(frame, 1);
        copy.reset(); // destroying a copy must not mark the original dead
    }
    EXPECT_EQ(destroys, 1);
}
#endif

TEST(Component, ProfileCategoryDefaultsToOther) {
    EXPECT_EQ(PlainComponent{}.profile_category(), ProfileCategory::other);
}
