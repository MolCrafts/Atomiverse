#include "cpu/potentials/damped_coulomb_helpers.h"
#include "cpu/potentials/ghost_charge_helpers.h"
#include "cpu/potentials/pair_virial_helpers.h"

using namespace ATV::cpu;
using namespace atv_test::potentials;

TEST(PairCoulDSF, ConstructorRejectsInvalidDampingAndCutoff) {
    expect_damping_domain<PairCoulDSF>();
}
TEST(PairCoulDSF, SetSpecialBondsRejectsInvalidWeights) {
    expect_shell_domain<PairCoulDSF>();
}
TEST(PairCoulDSF, BuildRejectsUnresolvedShells) {
    expect_unresolved_shells_rejected<PairCoulDSF>();
}
TEST(PairCoulDSF, LaunchCountsOnlyOwnedSelfWithoutNeighbors) {
    expect_isolated_self<PairCoulDSF>();
}
TEST(PairCoulDSF, LaunchRetainsShiftAndRefreshesSelfAtStrictCutoff) {
    expect_shifted_exclusion<PairCoulDSF>();
}
TEST(PairCoulDSF, DeclareGhostsReadsStableCharge) {
    expect_declares_ghost_charge_read_at_stable_freshness(PairCoulDSF{.32, 7});
}
TEST(PairCoulDSF, LaunchHonorsIndependentRequests) {
    expect_force_and_stress_requests_independent(
        PairCoulDSF{.32, kVirialCutoff});
}

TEST(PairCoulWolf, ConstructorRejectsInvalidDampingAndCutoff) {
    expect_damping_domain<PairCoulWolf>();
}
TEST(PairCoulWolf, SetSpecialBondsRejectsInvalidWeights) {
    expect_shell_domain<PairCoulWolf>();
}
TEST(PairCoulWolf, BuildRejectsUnresolvedShells) {
    expect_unresolved_shells_rejected<PairCoulWolf>();
}
TEST(PairCoulWolf, LaunchCountsOnlyOwnedSelfWithoutNeighbors) {
    expect_isolated_self<PairCoulWolf>();
}
TEST(PairCoulWolf, LaunchRetainsShiftAndRefreshesSelfAtStrictCutoff) {
    expect_shifted_exclusion<PairCoulWolf>();
}
TEST(PairCoulWolf, DeclareGhostsReadsStableCharge) {
    expect_declares_ghost_charge_read_at_stable_freshness(PairCoulWolf{.32, 7});
}
TEST(PairCoulWolf, LaunchHonorsIndependentRequests) {
    expect_force_and_stress_requests_independent(
        PairCoulWolf{.32, kVirialCutoff});
}
