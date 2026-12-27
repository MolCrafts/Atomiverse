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

TEST(IPEA, BuildRejectsUnsupportedElement) {
    IPEA ipea;
    auto f = qm::make_fluorine_atom();
    cpu::Context ctx;
    try {
        ipea.build({ctx, f});
        FAIL() << "expected throw for unsupported Z";
    } catch (const std::runtime_error& e) {
        const std::string message(e.what());
        EXPECT_NE(message.find("unsupported element"), std::string::npos);
        EXPECT_NE(message.find("H/C/N/O"), std::string::npos);
    }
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

TEST(IPEA, LaunchRefreshesGeometryAndRetainsNeutralForcesAfterIonSolves) {
    cpu::Context ctx;
    IPEA method;
    auto f = qm::make_ch4();
    method.with_forces = true;
    method.build({ctx, f});
    method.launch({ctx, f, 0, 0});
    const double initial = method.last_energy();

    auto displaced = qm::make_ch4();
    displaced.span(kAtom_x)[1] += 0.01;
    auto reference = displaced;
    method.compute_vip = method.compute_vea = true;
    method.launch({ctx, displaced, 0, 1});
    IPEA fresh;
    fresh.with_forces = true;
    fresh.build({ctx, reference});
    fresh.launch({ctx, reference, 0, 0});
    EXPECT_NE(initial, method.last_energy());
    EXPECT_DOUBLE_EQ(fresh.last_energy(), method.last_energy());
    double total_charge = 0;
    for (int i = 0; i < displaced.nlocal(); ++i) {
        total_charge += displaced.span(kAtom_charge)[i];
        EXPECT_DOUBLE_EQ(displaced.span(kAtom_charge)[i],
                         reference.span(kAtom_charge)[i]);
        EXPECT_DOUBLE_EQ(displaced.span(kAtom_fx)[i],
                         reference.span(kAtom_fx)[i]);
        EXPECT_DOUBLE_EQ(displaced.span(kAtom_fy)[i],
                         reference.span(kAtom_fy)[i]);
        EXPECT_DOUBLE_EQ(displaced.span(kAtom_fz)[i],
                         reference.span(kAtom_fz)[i]);
    }
    EXPECT_NEAR(total_charge, 0., 1e-9);
}
