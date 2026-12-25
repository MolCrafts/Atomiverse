#include "atomiverse/cuda/observe/esp_charges.cuh"
#include "esp_charges_helpers.h"

using ATV::cuda::ChelpgCharges;
using ATV::cuda::MKCharges;

TEST(MKCharges, FitPotentialMatchesCpu) {
    compare_potential(MKCharges{}, ATV::cpu::MKCharges{});
}
TEST(MKCharges, FitPotentialCancelsOppositeErrorsAtOneProbe) {
    check_inconsistent_samples(MKCharges{});
}

TEST(MKCharges, FitPotentialHoldsNonzeroTotalChargeExactly) {
    check_ion(MKCharges{});
}
TEST(MKCharges, FitPotentialReturnsMinimumNormForCoincidentSites) {
    check_coincident(MKCharges{}, 0);
    check_coincident(MKCharges{}, 1e-9);
}
TEST(MKCharges, FitPotentialConvertsDeclaredUnits) { check_units(MKCharges{}); }
TEST(MKCharges, FitPotentialRejectsMismatchedSamples) {
    check_mismatch(MKCharges{});
}

TEST(ChelpgCharges, FitPotentialMatchesCpu) {
    compare_potential(ChelpgCharges{}, ATV::cpu::ChelpgCharges{});
}
TEST(ChelpgCharges, FitPotentialCancelsOppositeErrorsAtOneProbe) {
    check_inconsistent_samples(ChelpgCharges{});
}

TEST(ChelpgCharges, FitPotentialHoldsNonzeroTotalChargeExactly) {
    check_ion(ChelpgCharges{});
}
TEST(ChelpgCharges, FitPotentialReturnsMinimumNormForCoincidentSites) {
    check_coincident(ChelpgCharges{}, 0);
    check_coincident(ChelpgCharges{}, 1e-9);
}
TEST(ChelpgCharges, FitPotentialConvertsDeclaredUnits) {
    check_units(ChelpgCharges{});
}
TEST(ChelpgCharges, FitPotentialRejectsMismatchedSamples) {
    check_mismatch(ChelpgCharges{});
}
