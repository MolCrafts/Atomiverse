/// @file tests/cpu/semiempirical/test_dftb2_hubbard.cpp
/// @brief Unit tests of the +U term of DFTB2 (src/cpu/semiempirical/dftb2_hubbard.cpp).

#include <array>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include "cpu/semiempirical/dftb2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(DFTB2, CalcEnergyAddsTheHubbardTermOfTheAtomicPopulation)
{
    // Two neutral oxygen atoms: n = 6 of N = 8 spin orbitals, E_U = 2 · U/2 · n (1 − n/N) = 1.5 U.
    auto f = qm::make_o2();
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3});
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    d.calc_energy(f);
    const double plain = d.last_energy();
    std::array<double, 96> u{};
    u[8] = 2.0;
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa, false, u);
    d.calc_energy(f);
    EXPECT_NEAR(d.last_e_u(), 3.0, 1e-9);
    EXPECT_NEAR(d.last_energy() - plain, 3.0, 1e-9);
}

TEST(DFTB2, CalcEnergyTakesTheHubbardPopulationFromTheMullikenCharge)
{
    // The oxygen of water is negative: it holds more than its 6 valence electrons.
    auto f = qm::make_water();
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster};
    std::array<double, 96> u{};
    u[8] = 2.0;
    d.set_spin({}, false, u);
    d.calc_energy(f);
    const double charge = d.last_charges()[0];
    ASSERT_LT(charge, -0.1);
    const double n = 6 - charge;
    EXPECT_NEAR(d.last_e_u(), 0.5 * 2.0 * n * (1 - n / 8), 1e-12);
}
