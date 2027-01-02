/// @file tests/cpu/semiempirical/test_dftb3_3ob_settings.cpp
/// @brief A DFTB3 result belongs to one Hamiltonian and sampling.

#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace
{
// Symmetric H2 starts at the fixed point, including one alpha electron per
// site in the triplet. Compare reuse with a fresh method on the same frame.
// Absolute reuse tolerances are 1e-10 eV for energies and 1e-10 e for charges.
void check_change(DFTB3& method, DFTB3& fresh, cpu::Frame& frame, auto change)
{
    method.set_max_iter(1);
    fresh.set_max_iter(1);
    method.calc_energy(frame);
    ASSERT_TRUE(std::isfinite(method.last_energy()));
    ASSERT_EQ(method.last_charges().size(), 2U);
    if (method.multiplicity() > 1)
    {
        ASSERT_EQ(method.last_mulliken_spin().size(), 2U);
    }

    change(method);
    EXPECT_TRUE(std::isnan(method.last_energy()));
    EXPECT_TRUE(std::isnan(method.last_internal_energy()));
    EXPECT_TRUE(std::isnan(method.last_e2()));
    EXPECT_TRUE(std::isnan(method.last_e3()));
    EXPECT_TRUE(std::isnan(method.last_scc_residual()));
    EXPECT_EQ(method.last_scc_iterations(), 0);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_TRUE(method.last_mulliken_spin().empty());
    EXPECT_TRUE(method.last_occupations().empty());
    EXPECT_EQ(method.last_electron_count(), 0.);
    EXPECT_EQ(method.last_entropy(), 0.);

    change(fresh);
    method.calc_energy(frame);
    fresh.calc_energy(frame);
    EXPECT_NEAR(method.last_energy(), fresh.last_energy(), 1e-10);
    EXPECT_NEAR(method.last_internal_energy(), fresh.last_internal_energy(), 1e-10);
    EXPECT_NEAR(method.last_e2(), fresh.last_e2(), 1e-10);
    EXPECT_NEAR(method.last_e3(), fresh.last_e3(), 1e-10);
    ASSERT_EQ(method.last_charges().size(), 2U);
    ASSERT_EQ(fresh.last_charges().size(), 2U);
    for (int i = 0; i < 2; ++i)
        EXPECT_NEAR(method.last_charges()[i], fresh.last_charges()[i], 1e-10);
}

void check_thermal_change(auto change)
{
    auto frame = atv_test::semiempirical::make_h2(3.5);
    DFTB3 method{DftbSkSet::ThreeOb, 300.};
    DFTB3 fresh{DftbSkSet::ThreeOb, 300.};
    check_change(method, fresh, frame, change);
    EXPECT_GT(method.last_entropy(), 0.);
    EXPECT_EQ(method.last_occupations().size(), 2U);
}
} // namespace

TEST(DFTB3, ConstructorDistinguishesChargeFromExplicitZeroKelvin)
{
    const DFTB3 neutral{DftbSkSet::ThreeOb, 0};
    EXPECT_FALSE(neutral.hubbard_du_ha());
    for (const auto boundary : {DftbBoundary::cluster, DftbBoundary::lattice})
    {
        const DFTB3 uncharged{DftbSkSet::ThreeOb, boundary, 0};
        EXPECT_FALSE(uncharged.hubbard_du_ha());
    }
    const DFTB3 cold{DftbSkSet::ThreeOb, 0.};
    const DFTB3 explicit_cluster{DftbSkSet::ThreeOb, DftbBoundary::cluster, 0.};
    EXPECT_EQ(cold.hubbard_du_ha(), basis_data::k3obHubbardDerivsHa);
    EXPECT_EQ(explicit_cluster.hubbard_du_ha(), cold.hubbard_du_ha());
}

TEST(DFTB3, ConstructorValidatesTemperatureWithEitherBoundaryOverload)
{
    for (double invalid : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(DFTB3(DftbSkSet::ThreeOb, invalid), std::invalid_argument);
        EXPECT_THROW(DFTB3(DftbSkSet::ThreeOb, DftbBoundary::cluster, invalid), std::invalid_argument);
    }
    EXPECT_THROW(DFTB3(DftbSkSet::MioSketch, 0.), std::invalid_argument);
    EXPECT_THROW(DFTB3(DftbSkSet::MioSketch, DftbBoundary::lattice, 0.), std::invalid_argument);
}

TEST(DFTB3, SetThirdOrderPreservesThermalResultOnRejection)
{
    auto frame = atv_test::semiempirical::make_h2(3.5);
    DFTB3 method{DftbSkSet::ThreeOb, 300.};
    method.set_max_iter(1);
    method.calc_energy(frame);
    const double energy = method.last_energy();
    const double entropy = method.last_entropy();
    ASSERT_GT(entropy, 0.);
    EXPECT_THROW(method.set_third_order(static_cast<DftbThirdOrder>(-1)), std::invalid_argument);
    EXPECT_EQ(method.last_energy(), energy);
    EXPECT_EQ(method.last_entropy(), entropy);
}

TEST(DFTB3, SetThirdOrderClearsThermalResult)
{
    check_thermal_change([](DFTB3& m) { m.set_third_order(DftbThirdOrder::diagonal); });
}

TEST(DFTB3, SetHydrogenDampingClearsThermalResult)
{
    check_thermal_change([](DFTB3& m) { m.set_hydrogen_damping(3.5); });
}

TEST(DFTB3, SetHubbardDerivativesClearsThermalResult)
{
    check_thermal_change([](DFTB3& m) { m.set_hubbard_derivatives({}); });
}

TEST(DFTB3, SetDispersionClearsThermalResult)
{
    check_thermal_change([](DFTB3& m) { m.set_dispersion(DftbD3{}); });
}

TEST(DFTB3, SetSpinClearsTripletResult)
{
    auto frame = atv_test::semiempirical::make_h2();
    DFTB3 method{DftbSkSet::ThreeOb, 0, 3};
    DFTB3 fresh{DftbSkSet::ThreeOb, 0, 3};
    method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    check_change(method, fresh, frame, [](DFTB3& m) { m.set_spin(basis_data::kDftbSpinConstantsPbeHa, true); });
}

TEST(DFTB3, SetKPointsClearsGammaResult)
{
    auto frame = atv_test::semiempirical::make_h2();
    DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    DFTB3 fresh{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    fresh.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    check_change(method, fresh, frame, [](DFTB3& m) { m.set_k_points(electronic::MonkhorstPack{{3, 1, 1}}); });
}
