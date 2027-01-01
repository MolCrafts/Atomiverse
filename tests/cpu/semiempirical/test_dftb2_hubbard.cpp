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

TEST(DFTB2, CalcForcesUsesTheSameHubbardMeshAtEveryDisplacement)
{
    // DFTB+ 26.1, mio-1-1, C2 chain, 0 K, SCC 1e-10 e, Ewald 1e-11.
    // KPointsAndWeights x = -1/3, 0, 1/3 or -1/3, 0 with weights 2:1.
    // results.tag mermin_energy (27.211386245988 eV/Ha) plus equal filling
    // at U_C = 4 eV. Central differences at +/-1e-4 A. Inversion about the
    // midpoint makes both sites neutral even at the displaced geometries.
    auto frame = qm::make_h2(1.20);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 6;
    frame.box = cpu::Box::orthorhombic(2.70, 18., 18.);
    auto method = qm::one_cycle(DFTB2{DftbSkSet::MioSketch});
    method.set_convergence(1e-10);
    method.set_ewald(12., 1e-11);
    std::array<double, 96> u{};
    u[6] = 4.;
    method.set_spin({}, false, u);
    for (bool folded : {true, false})
    {
        SCOPED_TRACE(folded);
        method.set_k_points({.mesh = {3, 1, 1}, .time_reversal = folded});
        method.calc_forces(frame);
        EXPECT_NEAR(method.last_energy(), -83.896329910455, 1e-5);
        EXPECT_NEAR(method.last_e_u(), 8., 1e-5);
        EXPECT_NEAR(frame.span(kAtom_fx)[0], -9.0002505997, 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fx)[1], 9.0002505997, 1e-4);
        for (int i = 0; i < 2; ++i)
        {
            EXPECT_NEAR(frame.span(kAtom_fy)[i], 0., 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fz)[i], 0., 1e-4);
        }
    }
}
