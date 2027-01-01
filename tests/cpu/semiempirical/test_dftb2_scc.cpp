/// @file tests/cpu/semiempirical/test_dftb2_scc.cpp
/// @brief Unit tests of the Γ charge loop of DFTB2 (src/cpu/semiempirical/dftb2_scc.cpp).

#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include "cpu/semiempirical/dftb2_helpers.h"
#include "cpu/semiempirical/dftb2_predictor_probe.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(DFTB2, RunRejectsOverfilledBasisBeforeDiagonalization)
{
    auto frame = qm::make_h2();
    frame.meta.get(kEnergy) = 123.0;
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, -4};
    EXPECT_THROW(method.calc_energy(frame), std::runtime_error);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 123.0);
    EXPECT_FALSE(method.converged());
    EXPECT_FALSE(std::isfinite(method.last_energy()));
}

TEST(DFTB2, RunClosedShellNeedsNoSpinConstants)
{
    auto f = qm::make_h2();
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch});
    EXPECT_TRUE(d.spin_w_ha().empty());
    EXPECT_NO_THROW(d.calc_energy(f));
    EXPECT_TRUE(std::isfinite(d.last_energy()));
}

TEST(DFTB2, RunClosedShellIgnoresShellResolvedSpin)
{
    auto f = qm::make_h2();
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    d.set_spin({}, /*shell_resolved=*/true);
    EXPECT_NO_THROW(d.calc_energy(f));
}

// O2 has equal atomic spins already at the first iteration. Its opposite
// s and p residuals must still prevent convergence.
TEST(DFTB2, RunRejectsUnconvergedShellRedistribution)
{
    auto f = qm::make_o2();
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3};
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa, /*shell_resolved=*/true);
    d.set_max_iter(1);
    qm::expect_throw_has<std::runtime_error>([&] { d.calc_energy(f); }, {"SCC did not converge"});
}

TEST(DFTB2, RunAcceptsOpenShellWithSpinConstants)
{
    auto f = qm::make_o2();
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster, /*charge=*/0, /*multiplicity=*/3});
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    EXPECT_FALSE(d.shell_resolved_spin());
    EXPECT_NO_THROW(d.calc_energy(f));
}

TEST(DFTB2, ForcesMatchesDftbPlusH2Energy)
{
    // Offline pin: DFTB+ 24.1 + mio-1-1 H2 @ 0.74 Å → -18.36635052 eV.
    // Unit tol is looser than the regression (1e-3).
    auto f = qm::make_h2(0.74);
    DFTB2 dftb = qm::one_cycle(DFTB2{DftbSkSet::MioSketch});
    dftb.set_convergence(1e-8);
    dftb.calc_forces(f);
    constexpr double kPin = -18.36635052;
    EXPECT_NEAR(dftb.last_energy(), kPin, 5e-3);
}

TEST(DFTB2, CalcForcesThermalTripletWithFullAlphaAndEmptyBeta)
{
    auto frame = qm::make_h2();
    DFTB2 method = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3, 5000});
    method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    method.calc_forces(frame);
    // Two spatial orbitals leave exactly one determinant with M_S = 1.
    const auto occ = method.last_occupations();
    ASSERT_EQ(occ.size(), 4u);
    EXPECT_EQ(occ[0], 1.);
    EXPECT_EQ(occ[1], 1.);
    EXPECT_EQ(occ[2], 0.);
    EXPECT_EQ(occ[3], 0.);
    EXPECT_EQ(method.last_entropy(), 0.);
    EXPECT_EQ(method.last_internal_energy(), method.last_energy());
    EXPECT_TRUE(std::isfinite(frame.span(kAtom_fx)[0]));
}

namespace
{
struct ThermalSpinRow
{
    double free_ev;
    std::vector<double> charges, spins, occupations;
    std::vector<std::array<double, 3>> forces;
    void read(atv_test::Reference& in) { in(free_ev, charges, spins, occupations, forces); }
};
} // namespace

// DFTB+ 26.1, mio-1-1, neutral NO doublet and CH2 triplet, coordinates below
// in Å. Collinear spin with 1 and 2 fixed unpaired electrons, ShellResolvedSpin=No,
// W(H,C,N,O) = (-.072,-.023,-.026,-.028) Ha. Fermi kBT in Ha, SCC 1e-9 e.
// results.tag mermin_energy, gross_atomic_charges, gross_atomic_spins,
// number_of_electrons, filling and forces.
// 27.211386245988 eV/Ha and 1.8897261245650618 Bohr/Å. Seed the predictor
// from the reference charges and spins so only one SCC cycle is needed.
TEST(DFTB2, CalcForcesFermiFillsEachSpinAtFixedMultiplicity)
{
    const auto rows = atv_test::Reference::load<std::array<ThermalSpinRow, 4>>("dftb2_spin_fermi");
    auto no = qm::make_o2(.96);
    no.span(kAtom_atomic_number)[0] = 7;
    no.span(kAtom_mass)[0] = 14.007;
    no.span(kAtom_y)[1] = .72;
    auto ch2 = qm::make_water();
    ch2.span(kAtom_atomic_number)[0] = 6;
    ch2.span(kAtom_mass)[0] = 12.011;
    ch2.span(kAtom_x)[1] = 1.08;
    ch2.span(kAtom_y)[1] = .08;
    ch2.span(kAtom_z)[1] = -.02;
    ch2.span(kAtom_x)[2] = -.63;
    ch2.span(kAtom_y)[2] = .94;
    ch2.span(kAtom_z)[2] = .11;
    std::size_t index = 0;
    for (auto* frame : {&no, &ch2})
    {
        const bool doublet = frame == &no;
        const int bands = doublet ? 8 : 6;
        for (double temperature : {5000., 20000.})
        {
            SCOPED_TRACE(index);
            const auto& row = rows[index++];
            DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, doublet ? 2 : 3, temperature};
            method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
            method.set_predictor(0);
            method.set_convergence(1e-9);
            method.set_max_iter(1);
            // The 5000 K CH2 reference misses 5.37e-9 alpha electrons,
            // more than the SCC tolerance. Project only the initial guess
            // onto the exact totals with an equal correction per AO.
            auto charges = row.charges;
            auto spins = row.spins;
            const double charge_error = std::accumulate(charges.begin(), charges.end(), 0.);
            const double spin_error = std::accumulate(spins.begin(), spins.end(), 0.) - (method.multiplicity() - 1);
            for (std::size_t i = 0; i < charges.size(); ++i)
            {
                const double weight = (frame->span(kAtom_atomic_number)[i] == 1 ? 1. : 4.) / bands;
                charges[i] -= charge_error * weight;
                spins[i] -= spin_error * weight;
            }
            internal::Dftb2PredictorProbe::seed(method, *frame, charges, spins);
            method.calc_forces(*frame);
            ASSERT_EQ(method.last_scc_iterations(), 1);
            EXPECT_NEAR(method.last_energy(), row.free_ev, 1e-5);
            const auto occ = method.last_occupations();
            ASSERT_EQ(occ.size(), 2u * bands);
            ASSERT_EQ(row.occupations.size(), occ.size());
            EXPECT_NEAR(std::accumulate(occ.begin(), occ.begin() + bands, 0.), doublet ? 6. : 4., 1e-5);
            EXPECT_NEAR(std::accumulate(occ.begin() + bands, occ.end(), 0.), doublet ? 5. : 2., 1e-5);
            for (std::size_t i = 0; i < occ.size(); ++i)
                EXPECT_NEAR(occ[i], row.occupations[i], 1e-5) << i;
            const std::array force{frame->span(kAtom_fx), frame->span(kAtom_fy), frame->span(kAtom_fz)};
            for (std::size_t i = 0; i < row.charges.size(); ++i)
            {
                EXPECT_NEAR(method.last_charges()[i], row.charges[i], 1e-5);
                EXPECT_NEAR(method.last_mulliken_spin()[i], row.spins.at(i), 1e-5);
                for (std::size_t k = 0; k < 3; ++k)
                    EXPECT_NEAR(force[k][i], row.forces.at(i)[k], 1e-4) << i << "," << k;
            }
        }
    }
}
