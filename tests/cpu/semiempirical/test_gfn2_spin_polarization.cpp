/// @file tests/cpu/semiempirical/test_gfn2_spin_polarization.cpp
/// @brief GFN2 spin coupling and spin-polarized molecular forces.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/gfn2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using atv_test::semiempirical::gfn2::Molecule;

namespace qm = atv_test::semiempirical;

namespace
{
TEST(GFN2, ConstructorRejectsInvalidSpinCoupling)
{
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::cluster, std::numeric_limits<double>::infinity()}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::lattice, 1.}), std::invalid_argument);
}

TEST(GFN2, SetSpinPolarizationProtectsPreparedOrbitalChannels)
{
    auto h2 = qm::make_h2();
    cpu::FramePairs pairs(h2, 2., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    GFN2 method{0, 3};
    method.build({ctx, h2});
    EXPECT_THROW(method.set_spin_polarization(1.), std::logic_error);
    EXPECT_EQ(method.spin_scale(), 0.);
    method.destroy({ctx, h2});
    method.set_spin_polarization(1.);
    method.build({ctx, h2});
    method.set_spin_polarization(0.5);
    EXPECT_THROW(method.set_spin_polarization(0.), std::logic_error);
    EXPECT_EQ(method.spin_scale(), 0.5);
    method.destroy({ctx, h2});
}

// tblite 0.8.0 Result.get("orbital-energies") in Eh times 27.211386245988 eV/Eh
// and Result.get("orbital-occupations") in e. Same inputs as the forces below.
template <std::size_t N>
void check_spectrum(std::span<const double> levels, std::span<const double> occupations, double gap,
                    const std::array<double, N>& reference, std::size_t filled)
{
    ASSERT_EQ(levels.size(), N);
    ASSERT_EQ(occupations.size(), N);
    for (std::size_t i = 0; i < N; ++i)
    {
        SCOPED_TRACE(i);
        EXPECT_NEAR(levels[i], reference[i], 1e-4);
        EXPECT_NEAR(occupations[i], i < filled ? 1. : 0., 1e-5);
    }
    if (filled == 0 || filled == N)
    {
        EXPECT_TRUE(std::isnan(gap));
    }
    else
    {
        EXPECT_NEAR(gap, reference[filled] - reference[filled - 1], 1e-4);
    }
}

void place_atoms(cpu::Frame& frame, const Molecule& molecule)
{
    frame.box = cpu::Box::cubic(20.);
    for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
    {
        const auto& atom = molecule.atoms[i];
        frame.span(kAtom_atomic_number)[i] = static_cast<int>(atom[0]);
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(atom[1]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(atom[2]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(atom[3]);
    }
}

void check_atoms(const GFN2& method, const cpu::Frame& frame, const Molecule& molecule)
{
    ASSERT_EQ(method.last_charges().size(), molecule.atoms.size());
    for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
    {
        const auto& atom = molecule.atoms[i];
        EXPECT_NEAR(method.last_charges()[i], atom[4], 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fx)[i], atom[5], 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], atom[6], 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], atom[7], 1e-3);
    }
}

TEST(GFN2, CalcForcesMatchesSpinPolarizedMolecules)
{
    // tblite 0.8.0, GFN2-xTB, neutral, uhf=M-1, spin-polarization 0 and 1,
    // 0 K, accuracy 1e-4, max-iter 500. Energy and relaxed shift in eV.
    // Z, xyz [Å], charges [e], negative gradient [eV/Å]. 27.211386245988 eV/Eh,
    // 1.8897261245650618 Bohr/Å. Omitting the interaction matches scale zero.
    const auto check = [](int multiplicity, double shared, double shift, const Molecule& molecule) {
        SCOPED_TRACE(molecule.name);
        cpu::Frame frame(static_cast<LocalInt>(molecule.atoms.size()));
        place_atoms(frame, molecule);
        GFN2 common{0, multiplicity};
        GFN2 method{0, multiplicity};
        method.set_spin_polarization(1.);
        cpu::Frame shared_frame = frame;
        const auto evaluate = [](GFN2& model, cpu::Frame& geometry) {
            model.set_max_iter(500);
            model.set_convergence(2e-9);
            model.calc_forces(geometry);
            EXPECT_LT(model.last_scc_residual(), model.tol());
        };
        evaluate(common, shared_frame);
        evaluate(method, frame);
        const auto alpha = method.last_alpha_orbital_energies();
        const auto beta = method.last_beta_orbital_energies();
        EXPECT_TRUE(std::ranges::equal(method.last_orbital_energies(), alpha));
        if (molecule.name == "CH3")
        {
            check_spectrum(
                alpha, method.last_alpha_occupations(), method.last_alpha_homo_lumo_gap(),
                std::array{-15.87349190, -13.18299129, -13.14119161, -9.78234790, 2.20709886, 6.54676239, 6.88473959},
                4);
            check_spectrum(
                beta, method.last_beta_occupations(), method.last_beta_homo_lumo_gap(),
                std::array{-15.04460518, -12.55961683, -12.51320246, -8.24089875, 2.78353072, 7.15000150, 7.49159809},
                3);
            EXPECT_DOUBLE_EQ(method.last_homo_lumo_gap(), method.last_alpha_homo_lumo_gap());
            // First C-H entry of the total bond-orders matrix, tblite 0.8.0
            // with the same settings and coordinates as the energy below.
            EXPECT_NEAR(common.last_bond_orders().at(1), 0.9950602218506386, 1e-5);
            EXPECT_NEAR(method.last_bond_orders().at(1), 0.9886862726671877, 1e-5);
        }
        else if (molecule.name == "O2")
        {
            check_spectrum(alpha, method.last_alpha_occupations(), method.last_alpha_homo_lumo_gap(),
                           std::array{-22.79630342, -20.76969425, -18.32791187, -18.14550936, -18.14550936,
                                      -13.76116013, -13.76116013, -3.54850330},
                           7);
            check_spectrum(beta, method.last_beta_occupations(), method.last_beta_homo_lumo_gap(),
                           std::array{-21.21384655, -19.17635750, -16.78680078, -16.62975246, -16.62975246,
                                      -12.24540323, -12.24540323, -2.01827209},
                           5);
        }
        else if (molecule.name == "H")
        {
            check_spectrum(alpha, method.last_alpha_occupations(), method.last_alpha_homo_lumo_gap(),
                           std::array{-12.65622701}, 1);
            check_spectrum(beta, method.last_beta_occupations(), method.last_beta_homo_lumo_gap(),
                           std::array{-8.75819593}, 0);
        }
        EXPECT_NEAR(common.last_energy(), shared, 1e-4);
        EXPECT_NEAR(method.last_energy(), molecule.energy, 1e-4);
        EXPECT_NEAR(method.last_energy() - common.last_energy(), shift, 1e-4);
        check_atoms(method, frame, molecule);
        // Check stability against a tighter final exact SCC solve (1e-10 Eh).
        const double energy = method.last_energy();
        method.set_convergence(2e-10);
        method.calc_forces(frame);
        EXPECT_NEAR(energy, method.last_energy(), 1e-10 * 27.211386245988);

        // At zero scale the same orbitals must give identical results, even after a split solve.
        method.set_spin_polarization(0.);
        EXPECT_TRUE(method.last_alpha_orbital_energies().empty());
        EXPECT_TRUE(method.last_beta_orbital_energies().empty());
        EXPECT_TRUE(std::isnan(method.last_energy()));
        EXPECT_TRUE(method.last_charges().empty());
        EXPECT_TRUE(method.last_bond_orders().empty());
        EXPECT_EQ(method.last_scc_iterations(), 0);
        EXPECT_EQ(method.last_scc_residual(), 0.);
        evaluate(method, frame);
        EXPECT_TRUE(std::ranges::equal(method.last_beta_orbital_energies(), common.last_orbital_energies()));
        EXPECT_DOUBLE_EQ(method.last_energy(), common.last_energy());
        EXPECT_TRUE(std::ranges::equal(method.last_charges(), common.last_charges()));
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
                EXPECT_DOUBLE_EQ(frame.span(key)[i], shared_frame.span(key)[i]);
        }
    };
    check(2, -96.92236607057697, -0.385492362061413,
          {"CH3",
           -97.30785843263833,
           {
               {6, 0, 0, 0, -0.14606381045315553, 0.0658392581888323, 0.17536060273851317, 0.03319807182520776},
               {1, 1.09, 0.03, 0.02, 0.04759173020560237, -0.7181583284607443, -0.021258898226496924,
                -0.020319088033318885},
               {1, -0.56, 0.94, -0.04, 0.04866215895512083, 0.39107507678837633, -0.7970383668571929,
                0.02728891475756709},
               {1, -0.51, -0.96, 0.05, 0.04980992129243256, 0.26124399348353505, 0.6429366623451755,
                -0.04016789854945592},
           }});
    check(
        3, -79.81693124178963, -1.3516582974999096,
        {"CH2",
         -81.16858953928956,
         {
             {6, 0, 0, 0, -0.1287187221725976, -0.18200091268551297, 2.318797311829091, 0.23581034131603454},
             {1, 1.08, 0.08, -0.02, 0.0682012917645538, -0.4779755147441804, -0.5138611145281763, -0.03883251328448836},
             {1, -0.63, 0.94, 0.11, 0.060517430408047135, 0.6599764274296922, -1.804936197300915, -0.1969778280315462},
         }});
    check(
        3, -214.63331455515802, -0.757878447503515,
        {"O2",
         -215.3911930026614,
         {
             {8, 0, 0, 0, 4.884981308350689e-15, 6.428917998284721, 0.932438488300837, 0.6870599387479878},
             {8, 1.31, 0.19, 0.14, -6.217248937900877e-15, -6.428917998284721, -0.932438488300837, -0.6870599387479878},
         }});
    check(2, -94.5446230093965, -0.22865320745397355,
          {"PH2",
           -94.77327621685066,
           {
               {15, 0, 0, 0, -0.12335292947524451, 0.08266380671882839, 0.6713205010409726, 0.02541649260047306},
               {1, 1.4, 0.05, -0.03, 0.0670464416266634, -0.12353400587615367, -0.0009715919372505952,
                0.002787103174295188},
               {1, -0.08, 1.43, 0.06, 0.05630648784857817, 0.0408701991573249, -0.6703489091037222,
                -0.028203595774768258},
           }});
    check(2, -10.707211470600663, -0.974507769934446,
          {"H",
           -11.68171924053511,
           {
               {1, 0, 0, 0, -2.220446049250313e-16, 0, 0, 0},
           }});
}

TEST(GFN2, CalcForcesMatchesThermalSpinPolarization)
{
    // tblite 0.8.0 GFN2-xTB, neutral, uhf=M-1, spin-polarization=scale,
    // accuracy 1e-4, max-iter 500, temperature 10000 K (k_B below in Eh/K).
    // Result energy [eV], orbital-occupations [e], charges [e] and negative
    // gradient [eV/Å] for xyz [Å]. 27.211386245988 eV/Eh, 1.8897261245650618 Bohr/Å.
    // S/k_B = -sum(f ln f + (1-f) ln(1-f)) from both spin rows.
    constexpr double width = 10000. * 3.166808578545117e-6;
    const auto check = [](int multiplicity, double scale, double entropy, const std::vector<double>& alpha,
                          const std::vector<double>& beta, const Molecule& molecule) {
        SCOPED_TRACE(molecule.name);
        cpu::Frame frame(static_cast<LocalInt>(molecule.atoms.size()));
        place_atoms(frame, molecule);
        GFN2 method{0, multiplicity, DftbBoundary::cluster, scale, 10000.};
        method.set_max_iter(500);
        method.set_convergence(2e-9);
        method.calc_forces(frame);
        const auto a = method.last_alpha_occupations();
        const auto b = method.last_beta_occupations();
        ASSERT_EQ(a.size(), alpha.size());
        ASSERT_EQ(b.size(), beta.size());
        ASSERT_EQ(method.last_occupations().size(), a.size());
        EXPECT_NEAR(std::accumulate(a.begin(), a.end(), 0.), 4., 1e-9);
        EXPECT_NEAR(std::accumulate(b.begin(), b.end(), 0.), 5. - multiplicity, 1e-9);
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            EXPECT_NEAR(a[i], alpha[i], 1e-4);
            EXPECT_NEAR(b[i], beta[i], 1e-4);
            EXPECT_EQ(method.last_occupations()[i], a[i] + b[i]);
        }
        EXPECT_NEAR(method.last_entropy(), entropy, 1e-5);
        EXPECT_NEAR(method.last_energy(), molecule.energy, 1e-4);
        EXPECT_NEAR(method.last_internal_energy(), molecule.energy + width * entropy * units::kHartreeInEv, 1e-4);
        check_atoms(method, frame, molecule);
    };
    check(
        2, 1., 0.780405734509,
        {0.999999230823, 0.999983265602, 0.999982449369, 0.998967814152, 0.001055846856, 6.80672285e-6, 4.58647481e-6},
        {0.997011720368, 0.949876066105, 0.947276941831, 0.105834926239, 3.41844412e-7, 2.15967747e-9, 1.45179418e-9},
        {"CH3",
         -97.50248594013222,
         {{6, 0, 0, 0, -0.167842185745, 0.059357713535, 0.170370874910, 0.018919464744},
          {1, 1.09, 0.03, 0.02, 0.055140599017, -0.667018482823, -0.019228859989, -0.015086912600},
          {1, -0.56, 0.94, -0.04, 0.055853368237, 0.366783773601, -0.748026132292, 0.029554753323},
          {1, -0.51, -0.96, 0.05, 0.056848218492, 0.240876995688, 0.596884117371, -0.033387305468}}});
    check(3, 0.5, 1.013682993419,
          {0.999999318075, 0.999987533028, 0.999693941013, 0.999091159391, 0.001212584387, 1.54641040e-5},
          {0.988575251483, 0.857387457946, 0.114933350672, 0.039103850174, 8.85918978e-8, 1.13413749e-9},
          {"CH2",
           -80.73246020889827,
           {{6, 0, 0, 0, -0.168983558917, -0.436871977711, 1.681195067817, 0.178866913276},
            {1, 1.08, 0.08, -0.02, 0.087132149542, -0.315959642628, -0.220332129085, -0.013775136986},
            {1, -0.63, 0.94, 0.11, 0.081851409376, 0.752831620338, -1.460862938732, -0.165091776290}}});
}
} // namespace
