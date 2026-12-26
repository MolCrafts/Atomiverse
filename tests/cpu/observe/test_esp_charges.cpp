/// @file tests/cpu/observe/test_esp_charges.cpp
/// @brief Unit tests of `cpu::MKCharges` and `cpu::ChelpgCharges`
///        (cpu/observe/esp_charges.h): MK / CHELPG grid generation + constrained ESP fit on
///        synthetic point-charge potentials — no SCF run, no determinant.
///
/// The fit path is exercised through the public `fit_potential(V, grid,
/// frame, q_tot)` member: place known point charges at the H2O geometry,
/// evaluate their ANALYTIC Coulomb potential on the generated grids, and
/// the constrained LSQ must recover the charges (the model is exact, so
/// recovery is limited only by conditioning).

#include <limits>

#include "esp_charges_helpers.h"

using ATV::cpu::ChelpgCharges;
using ATV::cpu::MKCharges;

TEST(MKCharges, FitPotentialRecoversPointChargesOnGrid) {
    check_neutral(MKCharges{}, 364);
}

TEST(MKCharges, FitPotentialCancelsOppositeErrorsAtOneProbe) {
    check_inconsistent_samples(MKCharges{});
}

TEST(MKCharges, FitPotentialHoldsNonzeroTotalChargeExactly) {
    check_ion(MKCharges{});
}

TEST(MKCharges, FitPotentialReturnsFiniteMinimumNormForCoincidentSites) {
    check_coincident(MKCharges{}, 0.0);
    check_coincident(MKCharges{}, 1e-9);
}

TEST(MKCharges, FitPotentialConvertsDeclaredPotentialGeometryAndChargeUnits) {
    check_units(MKCharges{});
}

TEST(MKCharges, FitPotentialRejectsMismatchedSamples) {
    check_mismatch(MKCharges{});
}

TEST(MKCharges, GridRejectsElementWithoutBondiRadius) {
    EXPECT_THROW(MKCharges{}.grid(gold_atom()), std::invalid_argument);
}

TEST(ChelpgCharges, FitPotentialRecoversPointChargesOnGrid) {
    check_neutral(ChelpgCharges{}, 8485);
}

TEST(ChelpgCharges, FitPotentialCancelsOppositeErrorsAtOneProbe) {
    check_inconsistent_samples(ChelpgCharges{});
}

TEST(ChelpgCharges, FitPotentialHoldsNonzeroTotalChargeExactly) {
    check_ion(ChelpgCharges{});
}

TEST(ChelpgCharges, FitPotentialReturnsFiniteMinimumNormForCoincidentSites) {
    check_coincident(ChelpgCharges{}, 0.0);
    check_coincident(ChelpgCharges{}, 1e-9);
}

TEST(ChelpgCharges,
     FitPotentialConvertsDeclaredPotentialGeometryAndChargeUnits) {
    check_units(ChelpgCharges{});
}

TEST(ChelpgCharges, FitPotentialRejectsMismatchedSamples) {
    check_mismatch(ChelpgCharges{});
}

TEST(ChelpgCharges, GridRejectsElementWithoutBondiRadius) {
    EXPECT_THROW(ChelpgCharges{}.grid(gold_atom()), std::invalid_argument);
}

TEST(ChelpgCharges, GridRejectsEmptyGeometry) {
    EXPECT_THROW(ChelpgCharges{}.grid(ATV::cpu::Frame(0)),
                 std::invalid_argument);
}

TEST(ChelpgCharges, GridRejectsInvalidSpacingAndPadding) {
    const auto frame = h2o_frame();
    EXPECT_THROW(ChelpgCharges{0.0}.grid(frame), std::invalid_argument);
    EXPECT_THROW((ChelpgCharges{0.3, -1.0}.grid(frame)), std::invalid_argument);
    EXPECT_THROW(
        ChelpgCharges{std::numeric_limits<double>::infinity()}.grid(frame),
        std::invalid_argument);
}
