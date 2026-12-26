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

TEST(MKCharges, GridMatchesCpuForRepeatedSamplingPatterns) {
    auto f = h2o_frame();
    const MKCharges model{{1.25, 1.75, 1.25}, 1.7};
    const ATV::cpu::MKCharges host{model.shell_scales, model.density_per_ang2};
    EXPECT_EQ(model.grid(f), host.grid(f));
}

TEST(ChelpgCharges, GridMatchesCpuAtInclusiveEndpoint) {
    auto f = h2o_frame();
    const ChelpgCharges model{0.4, 2.4};
    const ATV::cpu::ChelpgCharges host{model.spacing_ang, model.band_ang};
    EXPECT_EQ(model.grid(f), host.grid(f));
}
