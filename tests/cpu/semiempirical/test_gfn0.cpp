/// @file tests/cpu/semiempirical/test_gfn0.cpp
/// @brief Unit tests of `cpu::semiempirical::GFN0` (cpu/semiempirical/gfn0.h):
///        the unsupported-element refusal, the water energy and the analytic
///        forces of `launch()`. Table pins: basis_data/test_gfn0_tables.cpp.

#include <cmath>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN0, LaunchRejectsUnsupportedElement) {
    GFN0 gfn0;
    qm::expect_launch_rejects_fluorine(gfn0, {"unsupported"});
}

TEST(GFN0, LaunchGivesFiniteNegativeWaterEnergy) {
    auto f = qm::make_water();
    cpu::Context ctx;
    GFN0 gfn0;
    gfn0.build({ctx, f});
    gfn0.launch({ctx, f, 0, 0});
    EXPECT_TRUE(std::isfinite(gfn0.last_energy()));
    EXPECT_LT(gfn0.last_energy(), 0.0);
}

TEST(GFN0, LaunchForceMatchesCentralFiniteDifference) {
    qm::expect_force_matches_central_fd<GFN0>(qm::make_water, 1e-4, 3e-5);
}

TEST(GFN0, LaunchForceSumsToZero) {
    qm::expect_net_force_zero<GFN0>(qm::make_water);
}
