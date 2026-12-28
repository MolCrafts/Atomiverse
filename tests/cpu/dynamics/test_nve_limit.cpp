/// @file tests/cpu/dynamics/test_nve_limit.cpp
/// @brief Unit tests of `cpu::md::NVELimit` (cpu/dynamics/nve_limit.h).

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include <gtest/gtest.h>
#include <limits>

#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/dynamics/nve_limit.h"

namespace {

constexpr double kDt = 0.5;   // [fs] — the nuclear timestep under test
constexpr double kXmax = 0.1; // [Å]  — NVELimit displacement cap

} // namespace

/// The ctor is `(dt, xmax)`: the published timestep is the first argument.
TEST(NVELimit, AsTimestepProviderPublishesConstructorTimestep) {
    ATV::cpu::md::NVELimit nve{kDt, kXmax};
    const ATV::cpu::TimestepProvider* p = nve.as_timestep_provider();
    ASSERT_NE(p, nullptr) << "NVELimit must be a TimestepProvider";
    EXPECT_DOUBLE_EQ(p->timestep(), kDt);
}

TEST(NVELimit, ConstructorRejectsInvalidTimeOrDistance) {
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        EXPECT_THROW(ATV::cpu::md::NVELimit(bad, kXmax), std::invalid_argument);
        EXPECT_THROW(ATV::cpu::md::NVELimit(kDt, bad), std::invalid_argument);
    }
}

TEST(NVELimit, BuildRejectsMassThatIsNotPositive) {
    using namespace ATV;
    cpu::Context ctx;
    cpu::Frame f(1);
    cpu::md::NVELimit limit(kDt, kXmax);
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        f.span(kAtom_mass)[0] = bad;
        EXPECT_THROW(limit.build({ctx, f}), std::invalid_argument);
    }
    // The one zero that VirtualSites declares.
    f.span(kAtom_mass)[0] = 0;
    ctx.md.n_massless_sites = 1;
    EXPECT_NO_THROW(limit.build({ctx, f}));
}

TEST(NVELimit, LaunchCapsVectorAfterBothKicksAndDriftsOnlyOnce) {
    using namespace ATV;
    cpu::Context ctx;
    ctx.units = units::from_style("lj");
    cpu::Frame f(17);                  // Full SIMD batches plus a scalar tail.
    cpu::md::NVELimit limit(0.5, 2.5); // speed limit 5
    auto mass = f.span(kAtom_mass);
    auto vx = f.span(kAtom_vx);
    auto vy = f.span(kAtom_vy);
    auto vz = f.span(kAtom_vz);
    auto x = f.span(kAtom_x);
    mass[0] = mass[1] = 1;
    mass[2] = 2;
    mass[3] = 0;
    vx[0] = 4;
    vy[0] = -4;
    vz[0] = 2; // norm 6, all components below 5
    vx[1] = 3;
    vy[1] = 4;
    f.span(kAtom_fx)[2] = 24; // half-kicks of 3
    vx[3] = 7;
    mass[16] = 2;
    f.span(kAtom_fx)[16] = 24;
    limit.launch({ctx, f, slot_of(md::Phase::initial_integrate), 0});
    const double tol = 8 * std::numeric_limits<StorageReal>::epsilon();
    EXPECT_NEAR(vx[0], 10. / 3, tol);
    EXPECT_NEAR(vy[0], -10. / 3, tol);
    EXPECT_NEAR(vz[0], 5. / 3, tol);
    EXPECT_NEAR(x[0], 5. / 3, tol);
    EXPECT_NEAR(f.span(kAtom_y)[0], -5. / 3, tol);
    EXPECT_NEAR(f.span(kAtom_z)[0], 5. / 6, tol);
    EXPECT_EQ(vx[1], 3);
    EXPECT_EQ(vy[1], 4);
    EXPECT_EQ(vx[2], 3);
    EXPECT_EQ(x[2], 1.5);
    limit.launch({ctx, f, slot_of(md::Phase::final_integrate), 0});
    EXPECT_EQ(vx[2], 5);
    EXPECT_EQ(vx[16], vx[2]);
    EXPECT_EQ(x[16], x[2]);
    EXPECT_EQ(x[2], 1.5);
    EXPECT_EQ(vx[3], 7);
    EXPECT_EQ(x[3], 0);
}
