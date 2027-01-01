/// @file tests/cpu/semiempirical/test_dftb2_3ob.cpp
/// @brief Unit tests of DFTB2 on the 3ob set (src/cpu/semiempirical/dftb2_3ob.cpp).

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"

#include "cpu/semiempirical/dftb2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(DFTB2, CalcEnergyOfThreeObH2IsTheTwoOrbitalSolution)
{
    // Two equal s orbitals: ε = (e_s + h) / (1 + s), doubly occupied, no charge transfer.
    auto f = qm::make_h2(0.74);
    const double r = 0.74 * units::kAngstromInBohr;
    const auto& h = internal::element_3ob(1);
    cpu::linalg::RealMatrix hop = xt::zeros<double>({1, 1});
    cpu::linalg::RealMatrix overlap = xt::zeros<double>({1, 1});
    internal::fill_sk_block_3ob(h, h, 1, 1, r, 0, 0, r, hop, overlap, 0, 0);
    const double band = 2 * (h.e_s + hop(0, 0)) / (1 + overlap(0, 0));
    const double repulsion = internal::rep_3ob(internal::pair_3ob(1, 1), r);
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::ThreeOb, DftbBoundary::cluster});
    d.calc_energy(f);
    EXPECT_NEAR(d.last_e_band(), band * units::kHartreeInEv, 1e-10);
    EXPECT_NEAR(d.last_e_scc(), 0, 1e-12);
    EXPECT_NEAR(d.last_energy(), (band + repulsion) * units::kHartreeInEv, 1e-10);
}

TEST(DFTB2, CalcEnergyRejectsInvalidThreeObElectronCounts)
{
    // H2 has two valence electrons and room for four electrons in the singlet basis.
    auto f = qm::make_h2(0.74);
    for (int charge : {1, 4, -4, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()})
    {
        DFTB2 d{DftbSkSet::ThreeOb, DftbBoundary::cluster, charge};
        EXPECT_THROW(d.calc_energy(f), std::runtime_error);
    }
}

TEST(DFTB2, SetKPointsThreeObShiftedSingletonSamplesTheZoneBoundary)
{
    auto frame = qm::make_h2(.74);
    frame.box = cpu::Box::orthorhombic(3., 20., 20.);
    auto method = qm::one_cycle(DFTB2{DftbSkSet::ThreeOb});
    method.calc_energy(frame);
    const double gamma = method.last_energy();
    method.set_k_points({.offsets = std::array{1, 0, 0}});
    EXPECT_EQ(method.last_scc_iterations(), 0);
    EXPECT_TRUE(std::isnan(method.last_e_band()));
    method.calc_energy(frame);
    const double edge = method.last_energy();
    EXPECT_GT(std::abs(edge - gamma), 1e-4);
    // For a homonuclear dimer each point is neutral and has one occupied band.
    method.set_k_points({.mesh = {2, 1, 1}, .gamma_centered = true});
    method.calc_energy(frame);
    EXPECT_NEAR(method.last_energy(), .5 * (gamma + edge), 1e-10);
}

TEST(DFTB2, CalcEnergyRequiresThreeObSpinTableAndCompatibleOccupations)
{
    auto frame = qm::make_o2();
    DFTB2 triplet{DftbSkSet::ThreeOb, DftbBoundary::cluster, 0, 3};
    EXPECT_THROW(triplet.calc_energy(frame), std::invalid_argument);
    triplet.set_spin(basis_data::kDftbSpinConstantsPbeHa, true);
    triplet.set_max_iter(1);
    // Equal atomic moments do not imply converged s and p populations.
    qm::expect_throw_has<std::runtime_error>([&] { triplet.calc_energy(frame); }, {"SCC did not converge"});
    for (int multiplicity : {2, 7})
    {
        DFTB2 incompatible{DftbSkSet::ThreeOb, DftbBoundary::cluster, 0, multiplicity};
        incompatible.set_spin(basis_data::kDftbSpinConstantsPbeHa);
        EXPECT_THROW(incompatible.calc_energy(frame), std::runtime_error);
    }
}

TEST(DFTB2, LaunchRequiresFullMolecularSpinList)
{
    auto frame = qm::make_o2();
    DFTB2 d{DftbSkSet::ThreeOb, DftbBoundary::cluster, 0, 3};
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    ASSERT_NE(d.as_neighbor_consumer(), nullptr);
    cpu::Context ctx;
    d.build({ctx, frame});
    EXPECT_THROW(d.launch({ctx, frame, 0, 0}), std::runtime_error);
    cpu::FramePairs short_list(frame, .5, cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = short_list.context().runtime.md.full_pair_list;
    EXPECT_THROW(d.launch({ctx, frame, 0, 0}), std::runtime_error);
    cpu::FramePairs complete(frame, 2., cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = complete.context().runtime.md.full_pair_list;
    EXPECT_NO_THROW(d.launch({ctx, frame, 0, 0}));
    d.destroy({ctx, frame});
}

// DFTB+ 26.1, 3ob-3-1, neutral clusters on +x, 0 K, SCC 1e-10 e.
// Collinear spin with one unpaired electron (NO) or two (O2).
// Explicit SpinConstants [Ha] in ss,sp,ps,pp order:
// N (-.033,-.027,-.027,-.026), O (-.035,-.030,-.030,-.028).
// ShellResolvedSpin = No uses pp alone. Energy [Ha], gross charges [e]
// and forces [Ha/Bohr], atomic spins [e] from results.tag (mermin_energy).
TEST(DFTB2, CalcForcesThreeObSpinMatchesCollinearDiatomics)
{
    struct Pin
    {
        int z;
        double distance;
        bool resolved;
        double energy;
        double charge;
        double spin[2];
        double force;
    };
    constexpr Pin cases[] = {
        {7,
         1.15,
         true,
         -5.59421242205921,
         -.00201197437124967,
         {.662148381197281, .337851618802718},
         -.105462377776274},
        {7,
         1.15,
         false,
         -5.59421234752906,
         -.00201749502082471,
         {.662109612396032, .337890387603967},
         -.105460845503771},
        {8, 1.21, true, -6.47658977608670, 0., {1., 1.}, -.00117447195616055},
        {8, 1.21, false, -6.47658852224820, 0., {1., 1.}, -.00117450707303413},
    };
    for (const auto& pin : cases)
    {
        SCOPED_TRACE(pin.z);
        SCOPED_TRACE(pin.resolved);
        auto frame = qm::make_o2(pin.distance);
        frame.span(kAtom_atomic_number)[0] = pin.z;
        DFTB2 model{DftbSkSet::ThreeOb, DftbBoundary::cluster, 0, pin.z == 7 ? 2 : 3};
        model.set_spin(basis_data::kDftbSpinConstantsPbeHa, pin.resolved);
        model.set_convergence(1e-10);
        model.set_max_iter(300);
        model.calc_forces(frame);
        EXPECT_LE(model.last_scc_residual(), 1e-10);
        EXPECT_NEAR(model.last_energy(), pin.energy * units::kHartreeInEv, 1e-5);
        for (int a = 0; a < 2; ++a)
        {
            const double sign = a == 0 ? 1. : -1.;
            EXPECT_NEAR(model.last_charges()[a], sign * pin.charge, 1e-5);
            EXPECT_NEAR(model.last_mulliken_spin()[a], pin.spin[a], 1e-5);
            EXPECT_NEAR(frame.span(kAtom_fx)[a], sign * pin.force * units::kHartreePerBohrInEvPerAngstrom, 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fy)[a], 0., 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fz)[a], 0., 1e-4);
        }
    }
}

TEST(DFTB2, CalcForcesThreeObOneElectronIonHasNoBetaPopulation)
{
    // By inversion symmetry the single electron in H2+ is shared equally.
    auto frame = qm::make_h2(1.06);
    DFTB2 ion{DftbSkSet::ThreeOb, DftbBoundary::cluster, 1, 2};
    ion.set_spin(basis_data::kDftbSpinConstantsPbeHa, true);
    ion.set_max_iter(1);
    ion.calc_forces(frame);
    for (int a = 0; a < 2; ++a)
    {
        EXPECT_NEAR(ion.last_charges()[a], .5, 1e-10);
        EXPECT_NEAR(ion.last_mulliken_spin()[a], .5, 1e-10);
        EXPECT_TRUE(std::isfinite(frame.span(kAtom_fx)[a]));
    }
}
