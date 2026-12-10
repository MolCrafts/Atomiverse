/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief Unit tests of `cpu::semiempirical::GFN2` (cpu/semiempirical/gfn2.h):
///        the unsupported-element refusal, SCC convergence on water and the
///        analytic forces of `launch()`. Oracle energy: reg_gfn2-xtb-water;
///        table pins: basis_data/test_gfn2_xtb_tables.cpp.

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN2, LaunchRejectsUnsupportedElement) {
    GFN2 gfn2;
    gfn2.with_forces = false;
    qm::expect_launch_rejects_fluorine(gfn2,
                                       {"unsupported element", "H/C/N/O"});
}

TEST(GFN2, LaunchConvergesSccOnWater) {
    GFN2 gfn2;
    qm::expect_scc_converges_on_water(gfn2);
    EXPECT_EQ(gfn2.last_mulliken_dq().size(), 3u);
}

TEST(GFN2, LaunchForceMatchesCentralFiniteDifference) {
    // The SCC energy is stationary in P (Fock = ∂E/∂P, AES and D4 in the
    // Fock), so the analytic gradient is the exact derivative of E.
    qm::expect_force_matches_central_fd<GFN2>(qm::make_stretched_water, 1e-3,
                                              1.0e-4);
}

TEST(GFN2, LaunchForceSumsToZero) {
    qm::expect_net_force_zero<GFN2>(qm::make_stretched_water);
}
