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

using namespace ATV;
using namespace atv_test::esp;
using ATV::cpu::ChelpgCharges;
using ATV::cpu::MKCharges;

TEST(MKCharges, FitPotentialRecoversPointChargesOnGrid) { check_neutral(MKCharges{}, 364); }

TEST(MKCharges, FitPotentialCancelsOppositeErrorsAtOneProbe) { check_inconsistent_samples(MKCharges{}); }

TEST(MKCharges, FitPotentialHoldsNonzeroTotalChargeExactly) { check_ion(MKCharges{}); }

TEST(MKCharges, FitPotentialReturnsFiniteMinimumNormForCoincidentSites)
{
    check_coincident(MKCharges{}, 0.0);
    check_coincident(MKCharges{}, 1e-9);
}

TEST(MKCharges, FitPotentialConvertsDeclaredPotentialGeometryAndChargeUnits) { check_units(MKCharges{}); }

TEST(MKCharges, FitPotentialRejectsMismatchedSamples) { check_mismatch(MKCharges{}); }

TEST(MKCharges, GridRejectsElementWithoutBondiRadius)
{
    EXPECT_THROW((void)MKCharges{}.grid(gold_atom()), std::invalid_argument);
}

TEST(ChelpgCharges, FitPotentialRecoversPointChargesOnGrid) { check_neutral(ChelpgCharges{}, 8485); }

TEST(ChelpgCharges, FitPotentialResolvesOddSiteAndProbeCounts)
{
    const std::vector<double> expected{1.25, -0.75, 0.5, -1.5, 1.5};
    cpu::Frame frame(5);
    for (int a = 0; a < 5; ++a)
    {
        frame.span(kAtom_atomic_number)[a] = 1;
        frame.span(kAtom_x)[a] = 1.7 * a;
        frame.span(kAtom_y)[a] = 0.3 * (a % 2);
        frame.span(kAtom_z)[a] = 0.0;
    }
    const ChelpgCharges model{0.2};
    auto grid = model.grid(frame);
    ASSERT_GT(grid.size(), 10001u);
    grid.resize(10001);
    const auto v = point_charge_potential(frame, expected, grid);
    const auto q = model.fit_potential(v, grid, frame, 1.0);
    ASSERT_EQ(q.size(), expected.size());
    for (std::size_t a = 0; a < q.size(); ++a)
        EXPECT_NEAR(q[a], expected[a], 1e-9);
}

TEST(ChelpgCharges, FitPotentialCancelsOppositeErrorsAtOneProbe) { check_inconsistent_samples(ChelpgCharges{}); }

TEST(ChelpgCharges, FitPotentialHoldsNonzeroTotalChargeExactly) { check_ion(ChelpgCharges{}); }

TEST(ChelpgCharges, FitPotentialReturnsFiniteMinimumNormForCoincidentSites)
{
    check_coincident(ChelpgCharges{}, 0.0);
    check_coincident(ChelpgCharges{}, 1e-9);
}

TEST(ChelpgCharges, FitPotentialConvertsDeclaredPotentialGeometryAndChargeUnits) { check_units(ChelpgCharges{}); }

TEST(ChelpgCharges, FitPotentialRejectsMismatchedSamples) { check_mismatch(ChelpgCharges{}); }

TEST(ChelpgCharges, GridRejectsElementWithoutBondiRadius)
{
    EXPECT_THROW((void)ChelpgCharges{}.grid(gold_atom()), std::invalid_argument);
}

TEST(ChelpgCharges, GridRejectsEmptyGeometry)
{
    EXPECT_THROW((void)ChelpgCharges{}.grid(ATV::cpu::Frame(0)), std::invalid_argument);
}

TEST(MKCharges, ConstructorRejectsInvalidShells)
{
    EXPECT_THROW(MKCharges(std::vector<double>{}), std::invalid_argument);
    EXPECT_THROW(MKCharges({1.4, 0.0}), std::invalid_argument);
    EXPECT_THROW(MKCharges({1.4}, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

TEST(ChelpgCharges, ConstructorRejectsInvalidSpacingAndPadding)
{
    EXPECT_THROW(ChelpgCharges(0.0), std::invalid_argument);
    EXPECT_THROW(ChelpgCharges(0.3, -1.0), std::invalid_argument);
    EXPECT_THROW(ChelpgCharges{std::numeric_limits<double>::infinity()}, std::invalid_argument);
}
