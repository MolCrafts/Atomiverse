/// @file tests/cpu/semiempirical/test_ipea.cpp
/// @brief Unit tests of `cpu::semiempirical::IPEA` (cpu/semiempirical/ipea.h):
///        the unsupported-element refusal, SCC convergence,
///        the VIP/VEA switches and the analytic forces of `launch()`.
///        Table pins in basis_data/test_ipea_tables.cpp.

#include <array>
#include <cmath>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <span>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/ipea.h"
#include "atomiverse/cpu/units/frame.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(IPEA, BuildRejectsUnsupportedElement)
{
    IPEA ipea;
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 10;
    cpu::Context ctx;
    qm::expect_throw_has<std::runtime_error>([&] { ipea.build({ctx, f}); },
                                             {"unsupported element Z=10", "Use H/B/C/N/O/F/Si/P/S/Cl/Br/I"});
}

TEST(IPEA, ConstructorRejectsNonpositiveMultiplicity) { EXPECT_THROW(IPEA(0, 0), std::invalid_argument); }

TEST(IPEA, BuildChecksValenceParityAndCapacityBeforeNarrowing)
{
    auto f = qm::make_water();
    cpu::Context ctx;
    EXPECT_THROW(IPEA(0, 2).build({ctx, f}), std::runtime_error);
    EXPECT_THROW(IPEA(std::numeric_limits<int>::min()).build({ctx, f}), std::runtime_error);
    EXPECT_THROW(IPEA(std::numeric_limits<int>::max()).build({ctx, f}), std::runtime_error);
}

TEST(IPEA, SetComputeVipValidatesOneElectronSpinChanges)
{
    IPEA singlet;
    EXPECT_THROW(singlet.set_compute_vip(true, 1), std::invalid_argument);
    EXPECT_THROW(singlet.set_compute_vea(true, 3), std::invalid_argument);
    IPEA method(0, 2);
    method.set_compute_vip(true);
    EXPECT_EQ(method.vip_multiplicity(), 1);
    EXPECT_THROW(method.set_compute_vip(true, 0), std::invalid_argument);
    EXPECT_THROW(method.set_compute_vip(false, 3), std::invalid_argument);
    EXPECT_EQ(method.vip_multiplicity(), 1);
    method.set_compute_vip(false);
    EXPECT_FALSE(method.vip_multiplicity());
    EXPECT_FALSE(method.compute_vip());
}

TEST(IPEA, LaunchRejectsInfeasibleAttachmentAfterBuild)
{
    // H has two spatial orbitals. A three-electron doublet cannot add a third alpha.
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 1;
    cpu::FramePairs pairs(f, 1., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    IPEA method(-2, 2);
    method.build({ctx, f});
    method.launch({ctx, f, 0, 0});
    ASSERT_EQ(method.last_bond_orders().size(), 1U);
    EXPECT_NO_THROW((void)method.last_dipole());
    method.set_compute_vea(true, 3);
    EXPECT_THROW(method.launch({ctx, f, 0, 1}), std::runtime_error);
    EXPECT_TRUE(method.last_bond_orders().empty());
    EXPECT_THROW((void)method.last_dipole(), std::logic_error);
    EXPECT_TRUE(std::isnan(method.last_vea()));
}

TEST(IPEA, CopyRetainsIndependentDaughterSettingsAndWorkspace)
{
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 1;
    cpu::FramePairs pairs(f, 1., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    IPEA method(-2, 2);
    method.build({ctx, f});
    method.set_compute_vea(true);
    IPEA copy(method);
    method.set_compute_vea(false);
    EXPECT_FALSE(method.compute_vea());
    EXPECT_EQ(copy.vea_multiplicity(), 1);

    // A four-electron triplet exceeds H's two orbitals. This check needs
    // the copied basis and runs before either SCC solve.
    copy.set_compute_vea(true, 3);
    EXPECT_FALSE(method.vea_multiplicity());
    try
    {
        copy.launch({ctx, f, 0, 0});
        FAIL() << "expected orbital capacity error";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_STREQ(e.what(), "IPEA: spin population exceeds orbital capacity");
    }
    EXPECT_TRUE(std::isnan(copy.last_vea()));
    EXPECT_TRUE(std::isnan(copy.last_vip()));
    EXPECT_TRUE(std::isnan(method.last_vea()));
}

TEST(IPEA, CopyUsesBuiltWorkspaceForWaterCationAffinity)
{
    auto frame = qm::make_water();
    frame.box = cpu::Box{};
    cpu::FramePairs pairs(frame, 3., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    IPEA source(1, 2);
    source.set_compute_vea(true);
    source.build({ctx, frame});
    IPEA copy(source);
    source.set_compute_vea(false);
    // Launch directly so a rebuild cannot hide a missing workspace in the copy.
    copy.launch({ctx, frame, 0, 0});
    EXPECT_FALSE(source.compute_vea());
    EXPECT_TRUE(std::isnan(source.last_vea()));
    EXPECT_EQ(copy.vea_multiplicity(), 1);
    EXPECT_TRUE(std::isfinite(copy.last_vea()));
    EXPECT_TRUE(std::isnan(copy.last_vip()));
}

namespace
{
// tblite 0.8.0 IPEA1-xTB singlepoint, accuracy 0.01, kT=300*3.166808578545117e-6 Eh.
// orbital-energies [Eh] times 27.211386245988 eV/Eh, orbital-occupations [e].
// Both parents have four alpha electrons. The gap is the fifth level minus the fourth.
template <std::size_t N>
void check_parent_orbitals(const IPEA& method, const std::array<double, N>& levels,
                           const std::array<double, N>& occupations, double gap)
{
    ASSERT_EQ(method.last_orbital_energies().size(), N);
    ASSERT_EQ(method.last_occupations().size(), N);
    for (std::size_t i = 0; i < N; ++i)
    {
        SCOPED_TRACE(i);
        EXPECT_NEAR(method.last_orbital_energies()[i], levels[i], 1e-4);
        EXPECT_NEAR(method.last_occupations()[i], occupations[i], 1e-5);
    }
    EXPECT_NEAR(method.last_homo_lumo_gap(), gap, 1e-4);
}
} // namespace

TEST(IPEA, CalcEnergyKeepsWaterOrbitalsAfterBothIonSolves)
{
    // H2O, Q=0, uhf=0. O at the origin, H at (0.96,0,0) and (-0.24,0.93,0) Å.
    auto water = qm::make_water();
    IPEA method;
    method.set_compute_vip(true);
    method.set_compute_vea(true);
    method.calc_energy(water);
    check_parent_orbitals(method,
                          std::array{-25.6247529935, -17.2092185975, -14.5284649425, -12.6093822494, -7.1507523303,
                                     0.4524892103, 9.5923220937, 50.5073641121, 67.6592349372},
                          {2, 2, 2, 2, 0, 0, 0, 0, 0}, 5.4586299191);
}

TEST(IPEA, CalcForcesReturnsFractionalHydroxylOccupations)
{
    // OH radical, Q=0, uhf=1. The degenerate pi levels share three electrons.
    cpu::Frame hydroxyl(2);
    hydroxyl.span(kAtom_atomic_number)[0] = 8;
    hydroxyl.span(kAtom_atomic_number)[1] = 1;
    hydroxyl.span(kAtom_x)[1] = 0.96; // Å from O at the origin
    IPEA method(0, 2);
    method.calc_forces(hydroxyl);
    check_parent_orbitals(method,
                          std::array{-26.0667748600, -16.9084950721, -14.1582177540, -14.1582177540, -7.2035731124,
                                     2.3155309427, 36.7262935156},
                          {2, 2, 1.5, 1.5, 0, 0, 0}, 6.9546446416);
}

TEST(IPEA, LastOrbitalEnergiesRequireAnAcceptedParent)
{
    IPEA method;
    const auto expect_empty = [&] {
        EXPECT_TRUE(method.last_orbital_energies().empty());
        EXPECT_TRUE(method.last_occupations().empty());
        EXPECT_TRUE(std::isnan(method.last_homo_lumo_gap()));
    };
    expect_empty();
    auto water = qm::make_water();
    method.calc_energy(water);
    const double gap = method.last_homo_lumo_gap();
    ASSERT_TRUE(std::isfinite(gap));
    method.set_mixing(method.mix_beta());
    EXPECT_THROW(method.set_max_iter(0), std::invalid_argument);
    method.set_compute_vip(true);
    EXPECT_EQ(method.last_homo_lumo_gap(), gap);
    IPEA copy(method);
    method.set_convergence(1e-9);
    expect_empty();
    EXPECT_EQ(copy.last_homo_lumo_gap(), gap);
    method.calc_forces(water);
    ASSERT_FALSE(method.last_occupations().empty());
    cpu::Frame invalid(1);
    invalid.span(kAtom_atomic_number)[0] = 1;
    EXPECT_THROW(method.calc_energy(invalid), std::runtime_error);
    expect_empty();
    method.set_max_iter(1);
    EXPECT_THROW(method.calc_forces(water), std::runtime_error);
    expect_empty();
}

TEST(IPEA, LastHomoLumoGapNeedsAVirtualOrbital)
{
    // Fill both spatial orbitals to capacity to exercise the upper boundary.
    cpu::Frame atom(1);
    atom.span(kAtom_atomic_number)[0] = 1;
    IPEA method(-3);
    method.calc_energy(atom);
    EXPECT_EQ(method.last_orbital_energies().size(), 2U);
    EXPECT_TRUE(std::isnan(method.last_homo_lumo_gap()));
}

TEST(IPEA, CalcEnergyMatchesMethaneRedox)
{
    // tblite 0.8.0 IPEA1-xTB singlepoint, 300 K, accuracy 0.01, Q=0,+1,-1
    // with uhf=0,1,1. Methane H coordinates are ±0.629118 Å on each axis.
    // Both vertical gaps subtract the 4.84550412446845 eV calibration once.
    auto frame = qm::make_ch4();
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        for (int i = 1; i < frame.nlocal(); ++i)
            frame.span(key)[i] = std::copysign(0.629118, frame.span(key)[i]);
    }
    IPEA neutral;
    neutral.set_compute_vip(true);
    neutral.set_compute_vea(true);
    neutral.calc_energy(frame);
    EXPECT_NEAR(neutral.last_energy(), -127.09010863132106, 1e-4);
    EXPECT_NEAR(neutral.last_vip(), 13.009543935492529, 1e-4);
    EXPECT_NEAR(neutral.last_vea(), -1.4559509721342274, 1e-4);
    IPEA cation(1, 2);
    cation.calc_energy(frame);
    EXPECT_NEAR(cation.last_energy(), -109.23506057136008, 1e-4);
}

namespace
{
// tblite 0.8.0 IPEA1-xTB at 300 K and accuracy 0.01. The first N*N
// entries of "bond-orders" are the total matrix, followed for open shells
// by a separate spin channel. "dipole" is in e Bohr.
void check_parent_observables(const IPEA& method, std::span<const double> expected, std::array<double, 3> dipole)
{
    const auto n = method.last_charges().size();
    const auto orders = method.last_bond_orders();
    ASSERT_EQ(orders.size(), n * n);
    ASSERT_EQ(expected.size(), orders.size());
    for (std::size_t i = 0; i < n; ++i)
    {
        EXPECT_EQ(orders[i * n + i], 0.);
        for (std::size_t j = 0; j < n; ++j)
        {
            EXPECT_EQ(orders[i * n + j], orders[j * n + i]);
            EXPECT_NEAR(orders[i * n + j], expected[i * n + j], 1e-4);
        }
    }
    const auto moment = method.last_dipole();
    for (std::size_t k = 0; k < moment.size(); ++k)
        EXPECT_NEAR(moment[k], dipole[k], 1e-4); // e Bohr
}
} // namespace

TEST(IPEA, CalcEnergyRetainsWaterBondOrdersAndDipoleWithBothGaps)
{
    // tblite 0.8.0 IPEA1-xTB, Q=0, uhf=0. O at the origin, H at
    // (0.96,0,0) and (-0.24,0.93,0) Å, 1.8897261245650618 Bohr/Å.
    auto frame = qm::make_water();
    IPEA method;
    method.set_compute_vip(true);
    method.set_compute_vea(true);
    method.calc_energy(frame);
    constexpr double oh1 = 0.983133708863;
    constexpr double oh2 = 0.983124186895;
    constexpr double hh = 0.005321419495;
    constexpr std::array orders{0., oh1, oh2, oh1, 0., hh, oh2, hh, 0.};
    check_parent_observables(method, orders, {0.500640143295, 0.646187741677, 0.});
}

TEST(IPEA, CalcForcesMatchesAllylSpinStatesAndVerticalGaps)
{
    // tblite 0.8.0 IPEA1-xTB singlepoint, uhf=M-1, no spin polarization,
    // accuracy 0.01, 250 iterations, kT=300*3.166808578545117e-6 Eh.
    // Rows by (charge, M): E [eV], eight charges [e], -gradient [eV/Å]
    // with 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Å.
    constexpr int states[][2] = {{0, 2}, {1, 1}, {-1, 1}, {1, 3}, {-1, 3}};
    constexpr double xyz[][3] = {
        {-1.215, -0.348, 0.012},  {0, 0.358, 0},         {1.196, -0.351, -0.009}, {-2.154, 0.193, 0.031},
        {-1.217, -1.432, -0.015}, {0.011, 1.439, 0.023}, {2.142, 0.182, -0.021},  {1.199, -1.442, 0.018}};
    const auto pins = atv_test::Reference::load<std::array<std::array<double, 33>, 5>>("ipea_allyl");
    cpu::Frame frame(8);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i < 3 ? 6 : 1;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    for (std::size_t row = 0; row < pins.size(); ++row)
    {
        SCOPED_TRACE(row);
        const auto& pin = pins[row];
        const auto [charge, spin] = states[row];
        IPEA method(charge, spin);
        method.set_convergence(2e-7);
        if (charge == 0)
        {
            method.set_compute_vip(true);
            method.set_compute_vea(true, 3);
        }
        method.calc_forces(frame);
        EXPECT_LT(method.last_scc_residual(), method.tol());
        EXPECT_NEAR(method.last_energy(), pin[0], 1e-4);
        EXPECT_EQ(frame.meta.get(kEnergy), method.last_energy());
        ASSERT_EQ(method.last_charges().size(), 8U);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            SCOPED_TRACE(i);
            EXPECT_NEAR(method.last_charges()[i], pin[1 + i], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_charge)[i], pin[1 + i], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fx)[i], pin[9 + 3 * i], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fy)[i], pin[10 + 3 * i], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fz)[i], pin[11 + 3 * i], 1e-3);
        }
        if (charge == 0)
        {
            // Same doublet input. The first 64 entries are the total bond
            // orders in Frame row order, followed by the three dipole components.
            const auto values = atv_test::Reference::load<std::array<double, 67>>("ipea_allyl_observables");
            check_parent_observables(method, std::span(values).first<64>(), {values[64], values[65], values[66]});
            // From the five free energies, subtract 0.178069 * 27.21138505 eV once.
            EXPECT_NEAR(method.last_vip(), 7.50900513874047, 1e-4);
            EXPECT_NEAR(method.last_vea(), -1.462486936428638, 1e-4);
            method.set_compute_vip(true, 3);
            method.set_compute_vea(true);
            method.calc_energy(frame);
            EXPECT_NEAR(method.last_vip(), 11.221396740364876, 1e-4);
            EXPECT_NEAR(method.last_vea(), 0.5470179887161635, 1e-4);
        }
    }
}

namespace
{
constexpr double kSilane[][3] = {{0, 0, 0}, {.89, .84, .80}, {-.81, -.90, .87}, {.83, -.82, -.91}, {-.90, .88, -.85}};

void place_hydride(cpu::Frame& frame, int z, const double xyz[][3], double scale = 1.0)
{
    units::annotate(frame, "electronic");
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? z : 1;
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(scale * xyz[i][0]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(scale * xyz[i][1]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(scale * xyz[i][2]);
    }
}

template <std::size_t N>
void check_hydride(atv_test::Reference& pins, int z, const double (&xyz)[N][3])
{
    SCOPED_TRACE(z);
    cpu::Frame frame(N);
    place_hydride(frame, z, xyz);
    IPEA neutral;
    neutral.set_compute_vip(true);
    neutral.set_compute_vea(true);
    auto check = [&](IPEA& method) {
        SCOPED_TRACE(method.charge());
        double energy = 0;
        std::array<double, N> charges;
        std::array<std::array<double, 3>, N> forces;
        pins(energy, charges, forces);
        method.set_convergence(2e-7);
        method.calc_forces(frame);
        EXPECT_NEAR(method.last_energy(), energy, 1e-4);
        ASSERT_EQ(method.last_charges().size(), N);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            SCOPED_TRACE(i);
            EXPECT_NEAR(method.last_charges()[i], charges[i], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fx)[i], forces[i][0], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fy)[i], forces[i][1], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fz)[i], forces[i][2], 1e-3);
        }
    };
    check(neutral);
    IPEA cation(1, 2);
    check(cation);
    IPEA anion(-1, 2);
    check(anion);
    double vip = 0;
    double vea = 0;
    pins(vip, vea);
    EXPECT_NEAR(neutral.last_vip(), vip, 2e-4);
    EXPECT_NEAR(neutral.last_vea(), vea, 2e-4);
}
} // namespace

TEST(IPEA, CalcForcesMatchesBoraneAndSilaneRedox)
{
    // tblite 0.8.0 IPEA1-xTB singlepoint at these positions [Å], 300 K,
    // accuracy 0.01, max-iter 250, (charge, uhf) = (0,0), (+1,1), (-1,1).
    // Each state stores energy [eV], charges [e], then atom-major -gradient
    // [eV/Å] using 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Å.
    // Each molecule ends with E(+1)-E(0) and E(0)-E(-1), each less 4.84550412446845 eV.
    atv_test::Reference pins("ipea_b_si");
    constexpr double bh3[][3] = {{0, 0, 0}, {1.24, .06, -.04}, {-.57, 1.01, .09}, {-.63, -1.09, -.02}};
    check_hydride(pins, 5, bh3);
    check_hydride(pins, 14, kSilane);
}

TEST(IPEA, CalcEnergyConvergesForCompressedSilaneAnion)
{
    // tblite 0.8.0 IPEA1-xTB singlepoint, accuracy 0.01, Q=-1, uhf=1,
    // 300 K, kSilane [Å] scaled by 0.98. Energy [eV] at the polarized solution.
    cpu::Frame frame(std::size(kSilane));
    place_hydride(frame, 14, kSilane, 0.98);
    IPEA anion(-1, 2);
    anion.calc_energy(frame);
    EXPECT_NEAR(anion.last_energy(), -372.7517026917631, 1e-4);
}

namespace
{
void check_methyl_halides(int charge, auto check)
{
    // xtb 6.8.0, xtb_loadGFN1xTB with param_ipea-xtb.txt (SHA-256
    // 08a39b7854b915501d8ba87b7d3330f28932f293479a0dc52b502f039c19f122).
    // Independent xtb_singlepoint calls at 300 K, accuracy 0.01, maxiter 250,
    // (charge, uhf) = (0,0), (+1,1), (-1,1). For CH3F, CH3Cl, CH3Br and CH3I, each row
    // holds energy [eV], five charges [e] and atom-major -gradient [eV/Å]
    // using 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Å.
    // VIP and VEA follow the three rows, each shifted by -4.84550412446845 eV.
    struct Reference
    {
        std::array<std::array<double, 21>, 3> states;
        double vip, vea;
        [[nodiscard]] const auto& state(int charge) const { return states[charge == -1 ? 2 : charge]; }
        void read(atv_test::Reference& in) { in(states, vip, vea); }
    };
    using Pair = std::array<Reference, 2>;
    const auto light = atv_test::Reference::load<Pair>("ipea_f_cl");
    const auto heavy = atv_test::Reference::load<Pair>("ipea_br_i");
    struct Halide
    {
        int z;
        double height; // Angstrom
        const Reference& reference;
    };
    const Halide halides[] = {{9, 1.39, light[0]}, {17, 1.83, light[1]}, {35, 1.94, heavy[0]}, {53, 2.14, heavy[1]}};
    for (const auto& [z, height, reference] : halides)
    {
        SCOPED_TRACE(z);
        const double xyz[][3] = {
            {0, 0, 0}, {.08, -.06, height}, {1.03, .06, -.37}, {-.50, .91, -.33}, {-.57, -.84, -.42}};
        auto geometry = qm::make_ch4();
        units::annotate(geometry, "electronic");
        geometry.span(kAtom_atomic_number)[1] = z;
        for (int i = 0; i < geometry.nlocal(); ++i)
        {
            int axis = 0;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                geometry.span(key)[i] = static_cast<StorageReal>(xyz[i][axis++]);
        }
        IPEA method(charge, charge == 0 ? 1 : 2);
        method.set_convergence(2e-7);
        check(method, geometry, reference);
    }
}

void check_methyl_halide_energy(int charge)
{
    check_methyl_halides(charge, [](IPEA& method, cpu::Frame& frame, const auto& ref) {
        const auto& pin = ref.state(method.charge());
        method.calc_energy(frame);
        EXPECT_NEAR(method.last_energy(), pin[0], 1e-4);
        EXPECT_EQ(frame.meta.get(kEnergy), method.last_energy());
    });
}

void check_methyl_halide_forces(int charge)
{
    check_methyl_halides(charge, [](IPEA& method, cpu::Frame& frame, const auto& ref) {
        const auto& pin = ref.state(method.charge());
        method.calc_forces(frame);
        EXPECT_LT(method.last_scc_residual(), method.tol());
        EXPECT_NEAR(method.last_energy(), pin[0], 1e-4);
        EXPECT_EQ(frame.meta.get(kEnergy), method.last_energy());
        EXPECT_TRUE(std::isnan(method.last_vip()));
        EXPECT_TRUE(std::isnan(method.last_vea()));
        ASSERT_EQ(method.last_charges().size(), 5U);
        double total = 0;
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            SCOPED_TRACE(i);
            total += method.last_charges()[i];
            EXPECT_NEAR(method.last_charges()[i], pin[1 + i], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_charge)[i], pin[1 + i], 1e-4);
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                EXPECT_NEAR(frame.span(key)[i], pin[6 + 3 * i + axis++], 1e-3);
        }
        EXPECT_NEAR(total, method.charge(), 1e-6);
    });
}
} // namespace

TEST(IPEA, CalcEnergyMatchesNeutralMethylHalides) { check_methyl_halide_energy(0); }
TEST(IPEA, CalcEnergyMatchesMethylHalideCations) { check_methyl_halide_energy(1); }
TEST(IPEA, CalcEnergyMatchesMethylHalideAnions) { check_methyl_halide_energy(-1); }

TEST(IPEA, CalcForcesMatchesNeutralMethylHalides) { check_methyl_halide_forces(0); }
TEST(IPEA, CalcForcesMatchesMethylHalideCations) { check_methyl_halide_forces(1); }
TEST(IPEA, CalcForcesMatchesMethylHalideAnions) { check_methyl_halide_forces(-1); }

TEST(IPEA, CalcForcesMatchesMethylHalideIonization)
{
    check_methyl_halides(0, [](IPEA& method, cpu::Frame& frame, const auto& ref) {
        method.set_compute_vip(true);
        method.set_compute_vea(false);
        method.calc_forces(frame);
        EXPECT_NEAR(method.last_vip(), ref.vip, 1e-4);
        EXPECT_TRUE(std::isnan(method.last_vea()));
    });
}

TEST(IPEA, CalcForcesMatchesMethylHalideAttachment)
{
    check_methyl_halides(0, [](IPEA& method, cpu::Frame& frame, const auto& ref) {
        method.set_compute_vip(false);
        method.set_compute_vea(true);
        method.calc_forces(frame);
        EXPECT_TRUE(std::isnan(method.last_vip()));
        EXPECT_NEAR(method.last_vea(), ref.vea, 1e-4);
    });
}

TEST(IPEA, CalcForcesMatchesBothMethylHalideGaps)
{
    check_methyl_halides(0, [](IPEA& method, cpu::Frame& frame, const auto& ref) {
        method.set_compute_vip(true, 2);
        method.set_compute_vea(true, 2);
        method.calc_forces(frame);
        EXPECT_NEAR(method.last_vip(), ref.vip, 1e-4);
        EXPECT_NEAR(method.last_vea(), ref.vea, 1e-4);
    });
}

TEST(IPEA, LaunchKeepsWrappedReorderedParentThroughBothIonSolves)
{
    check_methyl_halides(0, [](IPEA& method, cpu::Frame& frame, const auto& ref) {
        // Move the halogen to row zero. Negative coordinates wrap across three faces.
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            std::swap(frame.span(key)[0], frame.span(key)[1]);
        std::swap(frame.span(kAtom_atomic_number)[0], frame.span(kAtom_atomic_number)[1]);
        units::annotate(frame, "metal");
        method.set_compute_vip(true);
        method.set_compute_vea(true);
        cpu::Evaluate driver;
        driver.set_units("metal");
        driver.set_neighbor(cpu::NeighborList<>{3., .2});
        driver.set_evaluator_ref(method);
        const auto x = frame.span(kAtom_x)[4];
        driver.run(frame);
        EXPECT_EQ(frame.span(kAtom_x)[4], x);
        const auto& pin = ref.state(0);
        EXPECT_NEAR(frame.meta.get(kEnergy), pin[0], 1e-4);
        EXPECT_NEAR(method.last_vip(), ref.vip, 1e-4);
        EXPECT_NEAR(method.last_vea(), ref.vea, 1e-4);
        ASSERT_EQ(method.last_charges().size(), 5U);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            const int original = i < 2 ? 1 - i : i;
            EXPECT_NEAR(method.last_charges()[i], pin[1 + original], 1e-4);
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                EXPECT_NEAR(frame.span(key)[i], pin[6 + 3 * original + axis++], 1e-3);
        }
    });
}

TEST(IPEA, LaunchConvergesSccOnWater)
{
    IPEA ipea;
    qm::expect_scc_converges_on_water(ipea);
}

TEST(IPEA, LaunchComputesVipVeaOnlyWhenRequested)
{
    {
        // Flags off: no vertical IP / EA.
        IPEA ipea;
        auto f = qm::make_water();
        f.box = cpu::Box{};
        cpu::FramePairs pairs(f, 3., cpu::NeighborListMode::Full);
        auto& ctx = pairs.context().runtime;
        ipea.set_convergence(1e-8);
        ipea.build({ctx, f});
        ipea.launch({ctx, f, 0, 0});
        EXPECT_TRUE(std::isnan(ipea.last_vip()));
        EXPECT_TRUE(std::isnan(ipea.last_vea()));
    }
    auto f = qm::make_ch4();
    f.box = cpu::Box{};
    cpu::FramePairs pairs(f, 3., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    IPEA ipea;
    ipea.set_compute_vip(true);
    ipea.set_compute_vea(true);
    ipea.set_convergence(1e-8);
    ipea.build({ctx, f});
    ipea.launch({ctx, f, 0, 0});
    EXPECT_TRUE(std::isfinite(ipea.last_vip()));
    EXPECT_TRUE(std::isfinite(ipea.last_vea()));
    EXPECT_GT(ipea.last_vip(), 5.0);
    EXPECT_LT(ipea.last_vip(), 20.0);
    EXPECT_GT(std::fabs(ipea.last_vea()), 0.1);
    EXPECT_LT(ipea.last_scc_residual(), ipea.tol());
}

TEST(IPEA, LaunchRefreshesGeometryAndRetainsNeutralForcesAfterIonSolves)
{
    IPEA method;
    auto f = qm::make_ch4();
    f.box = cpu::Box{};
    cpu::FramePairs pairs(f, 3., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    method.build({ctx, f});
    method.launch({ctx, f, 0, 0});
    const double initial = method.last_energy();

    auto displaced = qm::make_ch4();
    displaced.span(kAtom_x)[1] += 0.01;
    displaced.box = cpu::Box{};
    auto reference = displaced;
    method.set_compute_vip(true);
    method.set_compute_vea(true);
    method.launch({ctx, displaced, 0, 1});
    IPEA fresh;
    fresh.build({ctx, reference});
    fresh.launch({ctx, reference, 0, 0});
    EXPECT_NE(initial, method.last_energy());
    EXPECT_DOUBLE_EQ(fresh.last_energy(), method.last_energy());
    for (int i = 0; i < displaced.nlocal(); ++i)
    {
        EXPECT_DOUBLE_EQ(displaced.span(kAtom_fx)[i], reference.span(kAtom_fx)[i]);
        EXPECT_DOUBLE_EQ(displaced.span(kAtom_fy)[i], reference.span(kAtom_fy)[i]);
        EXPECT_DOUBLE_EQ(displaced.span(kAtom_fz)[i], reference.span(kAtom_fz)[i]);
    }
}

TEST(IPEA, CalcForcesMatchesPhosphoramidothioate)
{
    // tblite 0.8.0, IPEA1-xTB singlepoint for (MeO)(HO)P(=S)NH2,
    // charge=0, uhf=0, accuracy=0.01, kT=300*3.166808578545117e-6 Eh.
    // Z, xyz [Å], charges [e], negative gradient [eV/Å].
    // Conversion: 1.8897261245650618 Bohr/Å and 27.211386245988 eV/Eh.
    constexpr double atoms[][8] = {
        {15, 0, 0, 0, 0.3397179440, 0.6002520804, 0.5281824053, 0.5362077955},
        {16, 1.1, 1.17, 1.07, -0.3087279752, 0.5904460487, 0.4887273115, 0.3158287773},
        {7, 0.95, -1, -0.95, -0.2970207632, -1.1110588368, 0.3232254422, 0.2381769712},
        {8, -0.92, 0.9, -0.96, -0.2793371936, -1.7272573183, -1.5531773177, 0.8958189044},
        {8, -0.9, -1, 0.92, -0.2359192634, -1.0525208394, 1.0183440119, -0.9218404723},
        {6, -2.25, -0.62, 1.19, 0.0277702009, 0.5537744733, -0.8913402465, 0.3746211070},
        {1, 1.94, -0.98, -0.83, 0.1948624992, 0.7109808567, 0.0602665287, 0.0894554594},
        {1, 0.59, -1.9, -1.19, 0.1828549526, -0.1478772752, -0.6515993004, -0.4650475133},
        {1, -1.87, 0.72, -0.77, 0.2338318525, 1.4070434650, 0.6308267135, -0.8742799314},
        {1, -2.38, 0.45, 1.35, 0.0504803379, 0.2829556358, 0.1086370527, -0.1610650840},
        {1, -2.55, -1.12, 2.11, 0.0496426443, -0.0663681246, -0.1231785918, 0.0875486696},
        {1, -2.9, -0.95, 0.38, 0.0418447640, -0.0403701657, 0.0610859905, -0.1154246834},
    };
    cpu::Frame frame(std::size(atoms));
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = static_cast<int>(atoms[i][0]);
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(atoms[i][1]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(atoms[i][2]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(atoms[i][3]);
    }
    IPEA method;
    method.set_convergence(2e-7);
    method.calc_forces(frame);
    EXPECT_NEAR(method.last_energy(), -693.7067202539688, 1e-4);
    ASSERT_EQ(method.last_charges().size(), std::size(atoms));
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        SCOPED_TRACE(i);
        EXPECT_NEAR(method.last_charges()[i], atoms[i][4], 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fx)[i], atoms[i][5], 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], atoms[i][6], 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], atoms[i][7], 1e-3);
    }
}

TEST(IPEA, CalcForcesMatchesDiphosphaneAndDisulfane)
{
    // tblite 0.8.0 IPEA1-xTB, neutral singlets at 300 K, accuracy 0.01.
    // Coordinates in Å, energy [eV] and -gradient[0,0] along the nearly
    // axial P-P or S-S bond [eV/Å], same conversions as above.
    const auto check = [](int z, std::initializer_list<std::array<double, 3>> xyz, double energy, double fx) {
        cpu::Frame frame(static_cast<LocalInt>(xyz.size()));
        int i = 0;
        for (const auto& r : xyz)
        {
            frame.span(kAtom_atomic_number)[i] = i < 2 ? z : 1;
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(r[0]);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(r[1]);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(r[2]);
            ++i;
        }
        IPEA method;
        method.set_convergence(2e-7);
        method.calc_forces(frame);
        EXPECT_NEAR(method.last_energy(), energy, 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fx)[0], fx, 1e-3);
    };
    check(
        15,
        {{0, 0, 0}, {2.19, .07, -.09}, {-.25, 1.34, .43}, {-.32, -.62, 1.11}, {2.51, -1.28, -.38}, {2.39, .65, -1.34}},
        -198.70919704000693, 0.11454557);
    check(16, {{0, 0, 0}, {2.04, .1, -.07}, {-.26, 1.28, .37}, {2.34, .16, -1.36}}, -234.79653431934253, 0.03740152);
}
