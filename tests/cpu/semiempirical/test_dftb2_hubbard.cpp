/// @file tests/cpu/semiempirical/test_dftb2_hubbard.cpp
/// @brief Unit tests of the +U term of DFTB2 (src/cpu/semiempirical/dftb2_hubbard.cpp).

#include <array>

#include <gtest/gtest.h>

#include "atomiverse/core/plan.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/units/frame.h"

#include "cpu/semiempirical/dftb2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(DFTB2, LaunchStaysWithinFrameBudgetAfterChangingHubbardU)
{
    // An imported water molecule without image flags. Use a lattice for
    // the electronic calculation and molecular D3 for the dispersion.
    auto frame = qm::make_water();
    frame.box = cpu::Box::cubic(7.);
    frame.block("atoms").mark_unset("image");
    units::annotate(frame, "metal");
    Plan<cpu::Component> outer;
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(outer);
    runtime.set_frame(frame);
    runtime.build_components();
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::lattice};
    method.set_dispersion(DftbD3{});
    method.build_on(runtime);

    // Changing U after build refreshes the species on the next launch.
    // Apply the same lookup limit as Runtime for each request.
    auto launch = [&](bool forces, bool stress, double oxygen_u) {
        SCOPED_TRACE(::testing::Message() << "forces=" << forces << " stress=" << stress << " U=" << oxygen_u);
        std::array<double, 96> u{};
        u[8] = oxygen_u;
        method.set_spin({}, false, u);
        frame.begin_resolution_window(cpu::kResolveBudgetPerLaunch);
        method.launch({runtime.context(), frame, 0, 0, forces, stress});
        EXPECT_NO_THROW(frame.end_resolution_window("dftb2"));
    };
    for (bool forces : {false, true})
    {
        for (bool stress : {false, true})
        {
            launch(forces, stress, 0.);
            launch(forces, stress, 4.);
        }
    }
    method.destroy_on(runtime);
    runtime.destroy_components();
}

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

TEST(DFTB2, CalcStressUniformOpenShellPopulationHasNoHubbardVirial)
{
    // Inversion enforces n = 6 on each O for every strain. E_U = 1.5 U
    // is constant even though the triplet has nonzero spin shifts.
    auto f = qm::make_o2();
    f.box = cpu::Box::cubic(5.0);
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 3});
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    const auto plain = d.calc_stress(f);
    std::array<double, 96> u{};
    u[8] = 2.;
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa, false, u);
    ASSERT_TRUE(d.provides_system_stress());
    const auto corrected = d.calc_stress(f);
    for (std::size_t i = 0; i < plain.size(); ++i)
        EXPECT_NEAR(corrected[i], plain[i], 1e-9);
}

TEST(DFTB2, CalcStressIncludesHubbardChargeResponseUnderShear)
{
    // DFTB+ 26.1, neutral mio-1-1 water at Gamma, O:p H:s, 0 K, SCC
    // and Ewald 1e-11, Anderson 0.3. Cell columns and positions in Å,
    // converted to Bohr with 1.8897261245650618 Bohr/Å.
    // results.tag mermin_energy (27.211386245988 eV/Ha) plus
    // U n (1 - n/N)/2 per atom, n = valence - gross_atomic_charges.
    // Central differences at fixed fractional coordinates, |strain| = 5e-5
    // (also checked at 1e-4). Vary both shear entries and divide by 2.
    auto frame = qm::make_water();
    auto cell = Mat3::diagonal(5.1, 5.45, 5.8);
    cell(0, 1) = .77;
    cell(0, 2) = -.36;
    cell(1, 2) = .53;
    frame.box.set_cell(cell);
    constexpr double xyz[][3] = {{1.64, 1.71, 1.5}, {2.41, 1.77, 2.07}, {.90, 1.62, 2.11}};
    for (int a = 0; a < 3; ++a)
    {
        frame.span(kAtom_x)[a] = xyz[a][0];
        frame.span(kAtom_y)[a] = xyz[a][1];
        frame.span(kAtom_z)[a] = xyz[a][2];
    }
    constexpr double charges[] = {-0.59278185865679, 0.29672801019138, 0.29605384846541};
    constexpr double energy[] = {-110.96601195247183, -108.1905652424226};
    constexpr double stress[][6] = {{4.35349145367689e-03, -1.85661930361023e-04, -1.65886374468781e-04,
                                     3.23100419944877e-04, 4.79993436173756e-04, 5.81174073397951e-06},
                                    {4.03034999167007e-03, -1.39531445218716e-04, -1.54982958210735e-03,
                                     3.00747748455980e-04, 4.64137309045801e-04, 2.77444797074372e-05}};
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::lattice);
    method.set_convergence(1e-11);
    method.set_ewald(10., 1e-11);
    for (int active : {1, 0})
    {
        std::array<double, 96> u{};
        u[1] = active;
        u[8] = 4. * active;
        method.set_spin({}, false, u);
        const auto tensor = method.calc_stress(frame);
        EXPECT_NEAR(method.last_energy(), energy[active], 1e-5);
        for (int a = 0; a < 3; ++a)
            EXPECT_NEAR(frame.span(kAtom_charge)[a], charges[a], 1e-5);
        for (std::size_t i = 0; i < tensor.size(); ++i)
            EXPECT_NEAR(tensor[i], stress[active][i], 1e-5) << i;
    }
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
