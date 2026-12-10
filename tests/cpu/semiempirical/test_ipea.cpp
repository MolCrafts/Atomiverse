/// @file tests/cpu/semiempirical/test_ipea.cpp
/// @brief Unit tests of `cpu::semiempirical::IPEA` (cpu/semiempirical/ipea.h):
///        capability flags, the unsupported-element refusal, SCC convergence,
///        the VIP/VEA switches and the analytic forces of `launch()`.
///        Pins live in regressions/semiempirical/ipea-xtb, ipea-xtb-forces and
///        ipea-xtb-vip; table pins in basis_data/test_ipea_tables.cpp.

#include <cmath>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/ipea.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(IPEA, ProvidesForceIsTrue) {
    IPEA ipea;
    EXPECT_TRUE(ipea.provides_force());
}

TEST(IPEA, ProvidesEnergyIsTrue) {
    IPEA ipea;
    EXPECT_TRUE(ipea.provides_energy());
}

TEST(IPEA, LaunchRejectsUnsupportedElement) {
    IPEA ipea;
    ipea.with_forces = false;
    qm::expect_launch_rejects_fluorine(ipea,
                                       {"unsupported element", "H/C/N/O"});
}

TEST(IPEA, LaunchConvergesSccOnWater) {
    IPEA ipea;
    qm::expect_scc_converges_on_water(ipea);
}

TEST(IPEA, LaunchComputesVipVeaOnlyWhenRequested) {
    {
        // Flags off: no vertical IP / EA.
        IPEA ipea;
        auto f = qm::make_water();
        cpu::Context ctx;
        ipea.with_forces = false;
        ipea.scc_tol = 1e-8;
        ipea.build({ctx, f});
        ipea.launch({ctx, f, 0, 0});
        EXPECT_DOUBLE_EQ(ipea.last_vip(), 0.0);
        EXPECT_DOUBLE_EQ(ipea.last_vea(), 0.0);
    }
    auto f = qm::make_ch4();
    cpu::Context ctx;
    IPEA ipea;
    ipea.with_forces = false;
    ipea.compute_vip = true;
    ipea.compute_vea = true;
    ipea.scc_tol = 1e-8;
    ipea.build({ctx, f});
    ipea.launch({ctx, f, 0, 0});
    EXPECT_TRUE(std::isfinite(ipea.last_vip()));
    EXPECT_TRUE(std::isfinite(ipea.last_vea()));
    EXPECT_GT(ipea.last_vip(), 5.0);
    EXPECT_LT(ipea.last_vip(), 20.0);
    EXPECT_GT(std::fabs(ipea.last_vea()), 0.1);
    EXPECT_LT(ipea.last_scc_residual(), ipea.scc_tol);
}

TEST(IPEA, LaunchForceMatchesCentralFiniteDifference) {
    qm::expect_force_matches_central_fd<IPEA>(qm::make_water, 1e-4, 3e-5);
}

TEST(IPEA, LaunchForceSumsToZero) {
    qm::expect_net_force_zero<IPEA>(qm::make_water);
}
