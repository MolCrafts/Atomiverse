/// @file tests/cpu/semiempirical/test_dftb2_scc.cpp
/// @brief Unit tests of the Γ charge loop of DFTB2 (src/cpu/semiempirical/dftb2_scc.cpp).

#include <array>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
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

TEST(DFTB2, SetShellResolvedSccDetectsRedistributionAtFixedAtomicCharge)
{
    auto frame = qm::make_o2();
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3};
    method.set_max_iter(1);
    method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    method.calc_energy(frame);
    method.set_shell_resolved_scc(true);
    qm::expect_throw_has<std::runtime_error>([&] { method.calc_energy(frame); }, {"SCC did not converge"});
    EXPECT_TRUE(method.last_shell_populations().empty());
}

TEST(DFTB2, SetShellResolvedSccKeepsSeparateChargeAndSpinHistories)
{
    auto frame = qm::make_water();
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 1, 2};
    method.set_shell_resolved_scc(true);
    method.set_convergence(1e-10);
    method.set_predictor(0);
    method.set_max_iter(200);
    for (bool resolved : {false, true})
    {
        method.set_spin(basis_data::kDftbSpinConstantsPbeHa, resolved);
        for (int step = 0; step < 3; ++step)
        {
            method.calc_forces(frame);
            const auto& p = method.last_shell_populations();
            ASSERT_EQ(p.size(), 4u);
            EXPECT_NEAR(p[0] + p[1] + p[2] + p[3], 7., 1e-10);
            const auto& spin = method.last_mulliken_spin();
            ASSERT_EQ(spin.size(), 3u);
            EXPECT_NEAR(spin[0] + spin[1] + spin[2], 1., 1e-10);
        }
        EXPECT_EQ(method.last_scc_iterations(), 1);
    }
}

// DFTB+ 26.1, parser 12, mio-1-1 (H=s, C/O/N=p), neutral formamide
// in Angstrom below. Fermi 0 K, SCC tolerance 1e-10 e, ShellResolvedSCC
// Yes then No. detailed.out l-shell populations [e], results.tag
// mermin_energy [Ha], gross_atomic_charges [e] and forces [Ha/Bohr].
TEST(DFTB2, CalcForcesResolvesMioShellCharges)
{
    constexpr int z[] = {6, 8, 7, 1, 1, 1};
    constexpr double xyz[][3] = {{0., 0., 0.},      {1.22, .03, -.02},   {-.67, 1.17, .04},
                                 {-.54, -.96, .05}, {-1.68, 1.16, -.05}, {-.18, 2.05, .10}};
    constexpr double populations[] = {1.09425522, 2.50040953, 1.75296468, 4.72431045, 1.37492065,
                                      3.93949509, .99876647,  .82249226,  .79238565};
    constexpr double energies[] = {-8.52539278916349, -8.53026080765554};
    constexpr double charges[][6] = {{.40533525, -.47727513, -.31441574, .00123353, .17750774, .20761435},
                                     {.41674757, -.49372867, -.33897546, .01015430, .18753935, .21826290}};
    constexpr double forces[][6][3] = {{{.04332648333, .00438799860, .00316404756},
                                        {.01169263812, -.00885285797, -.00075730720},
                                        {-.03486287045, .00255327550, -.00004672073},
                                        {-.01942720762, -.01205225841, -.00208121276},
                                        {-.00744226924, .00542875028, .00122514675},
                                        {.00671322586, .00853509200, -.00150395362}},
                                       {{.04184755356, .00255280255, .00329784636},
                                        {.01127186668, -.00833028061, -.00073296396},
                                        {-.03421025209, .00217047184, -.00015266562},
                                        {-.01834490960, -.01088009835, -.00219086535},
                                        {-.00786826282, .00525407812, .00121217319},
                                        {.00730400427, .00923302645, -.00143352463}}};
    cpu::Frame frame(6);
    frame.box = cpu::Box::cubic(12.);
    for (int a = 0; a < 6; ++a)
    {
        frame.span(kAtom_atomic_number)[a] = z[a];
        frame.span(kAtom_x)[a] = xyz[a][0];
        frame.span(kAtom_y)[a] = xyz[a][1];
        frame.span(kAtom_z)[a] = xyz[a][2];
    }
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    for (int mode = 0; mode < 2; ++mode)
    {
        method.set_shell_resolved_scc(mode == 0);
        method.calc_forces(frame);
        EXPECT_LE(method.last_scc_residual(), method.tol());
        EXPECT_NEAR(method.last_energy(), energies[mode] * units::kHartreeInEv, 1e-5);
        const auto& p = method.last_shell_populations();
        ASSERT_EQ(p.size(), mode == 0 ? 9u : 0u);
        for (std::size_t i = 0; i < p.size(); ++i)
            EXPECT_NEAR(p[i], populations[i], 1e-5);
        const std::array components{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
        for (int a = 0; a < 6; ++a)
        {
            EXPECT_NEAR(frame.span(kAtom_charge)[a], charges[mode][a], 1e-5);
            for (int k = 0; k < 3; ++k)
                EXPECT_NEAR(components[k][a], forces[mode][a][k] * units::kHartreePerBohrInEvPerAngstrom, 1e-4);
        }
        // For a cluster the stress is its molecular virial divided by
        // the chosen box volume. Contract the signed reference forces.
        const auto stress = method.calc_stress(frame);
        constexpr int axes[][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
        for (std::size_t k = 0; k < stress.size(); ++k)
        {
            const auto [i, j] = axes[k];
            double virial = 0.;
            for (int a = 0; a < 6; ++a)
                virial += xyz[a][i] * forces[mode][a][j];
            EXPECT_NEAR(stress[k], virial * units::kHartreePerBohrInEvPerAngstrom / frame.box.volume(), 1e-5);
        }
    }
}

TEST(DFTB2, LaunchShellSccRequiresFullMolecularRows)
{
    auto frame = qm::make_h2();
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_shell_resolved_scc(true);
    ASSERT_NE(method.as_neighbor_consumer(), nullptr);
    cpu::Context ctx;
    method.build({ctx, frame});
    EXPECT_THROW(method.launch({ctx, frame}), std::invalid_argument);
    cpu::FramePairs short_list(frame, .5, cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = short_list.context().runtime.md.full_pair_list;
    EXPECT_THROW(method.launch({ctx, frame}), std::invalid_argument);
    cpu::FramePairs full_list(frame, 1., cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = full_list.context().runtime.md.full_pair_list;
    method.launch({ctx, frame});
    EXPECT_EQ(method.last_shell_populations().size(), 2u);
}

namespace
{
using Cartesian = std::array<double, 3>;

struct FieldResult
{
    double energy;
    std::vector<double> charges;
    std::vector<Cartesian> forces;

    void read(atv_test::Reference& in) { in(energy, charges, forces); }
};

// DFTB+ 26.1, parser 12, molecular SCC 1e-10 e at 0 K, H=s, C/O=p.
// results.tag extrapolated0_energy, gross_atomic_charges and forces for each geometry
// below, in order: no field, ElectricField.External ±(0.04,-0.08,0.08) V/Å.
// Cartesian origin (0,0,0). Convert with 1.8897261245650618 Bohr/Å and
// 27.211386245988 eV/Ha. The bounds include SCC and interpolation error.
TEST(DFTB2, SetElectricFieldMatchesMolecularEnergyShiftsChargesAndForces)
{
    using Fields = std::array<FieldResult, 3>;
    const auto pins = atv_test::Reference::load<std::array<std::array<Fields, 3>, 2>>("dftb2_field");
    constexpr std::array sets{DftbSkSet::MioSketch, DftbSkSet::ThreeOb};
    constexpr std::array signs{0., 1., -1.};
    for (std::size_t set = 0; set < sets.size(); ++set)
    {
        SCOPED_TRACE(set);
        DFTB2 method{sets[set], DftbBoundary::cluster};
        method.set_convergence(1e-10);
        method.set_max_iter(300);
        const auto check = [&](const std::vector<int>& species, const std::vector<Cartesian>& xyz, const Fields& refs) {
            const auto n = species.size();
            ASSERT_EQ(xyz.size(), n);
            cpu::Frame frame(static_cast<int>(n));
            frame.box = cpu::Box::cubic(6.);
            for (std::size_t a = 0; a < n; ++a)
            {
                frame.span(kAtom_atomic_number)[a] = species[a];
                frame.span(kAtom_x)[a] = xyz[a][0];
                frame.span(kAtom_y)[a] = xyz[a][1];
                frame.span(kAtom_z)[a] = xyz[a][2];
            }
            std::optional<double> baseline;
            for (int state : {0, 1, 2, 0})
            {
                SCOPED_TRACE(state);
                const auto& pin = refs[state];
                const double sign = signs[state];
                method.set_electric_field({sign * .04, -sign * .08, sign * .08});
                method.calc_forces(frame);
                const double energy = method.last_energy();
                EXPECT_NEAR(energy, pin.energy, 1e-5);
                if (!baseline)
                    baseline = energy;
                EXPECT_NEAR(energy - *baseline, pin.energy - refs[0].energy, 1e-5);
                ASSERT_EQ(pin.charges.size(), n);
                ASSERT_EQ(pin.forces.size(), n);
                for (std::size_t a = 0; a < n; ++a)
                {
                    EXPECT_NEAR(frame.span(kAtom_charge)[a], pin.charges[a], 1e-5);
                    EXPECT_NEAR(frame.span(kAtom_fx)[a], pin.forces[a][0], 1e-4);
                    EXPECT_NEAR(frame.span(kAtom_fy)[a], pin.forces[a][1], 1e-4);
                    EXPECT_NEAR(frame.span(kAtom_fz)[a], pin.forces[a][2], 1e-4);
                }
                // At fixed laboratory field, affine strain gives sym(F R^T)/volume.
                const auto stress = method.calc_stress(frame);
                constexpr std::array<int, 6> row{0, 1, 2, 0, 0, 1};
                constexpr std::array<int, 6> col{0, 1, 2, 1, 2, 2};
                for (int v = 0; v < 6; ++v)
                {
                    const int i = row[v];
                    const int j = col[v];
                    double virial = 0.;
                    for (std::size_t a = 0; a < n; ++a)
                        virial += .5 * (pin.forces[a][i] * xyz[a][j] + pin.forces[a][j] * xyz[a][i]);
                    EXPECT_NEAR(stress[v], virial / frame.box.volume(), 1e-5);
                }
            }
        };
        std::vector<Cartesian> water{{0, 0, 0}, {.757, 0, .586}, {-.742, .062, .612}};
        check({8, 1, 1}, water, pins[set][0]);
        check({6, 8}, {{.2, .3, -.5}, {1.23, .02, -.11}}, pins[set][1]);
        auto dimer = water;
        for (auto [x, y, z] : water)
            dimer.push_back({x + 1.98, y + .1, z + 2.02});
        check({8, 1, 1, 8, 1, 1}, dimer, pins[set][2]);
    }
}
} // namespace

TEST(DFTB2, SetElectricFieldUsesFixedOriginForOpenShellIon)
{
    // H2+ has total force Q E. Translating along y changes the potential
    // energy by -Q E_y dy while the internuclear separation stays fixed.
    auto frame = qm::make_h2(1.05);
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 1, 2};
    method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    method.set_convergence(1e-10);
    method.set_electric_field({.04, -.08, .08});
    method.calc_forces(frame);
    const double before = method.last_energy();
    EXPECT_NEAR(frame.span(kAtom_fx)[0] + frame.span(kAtom_fx)[1], .04, 1e-10);
    EXPECT_NEAR(frame.span(kAtom_fy)[0] + frame.span(kAtom_fy)[1], -.08, 1e-10);
    EXPECT_GT(frame.span(kAtom_charge)[1], frame.span(kAtom_charge)[0]);
    frame.span(kAtom_y)[0] = frame.span(kAtom_y)[1] = 2.;
    method.calc_energy(frame);
    EXPECT_NEAR(method.last_energy() - before, .16, 1e-10);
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
