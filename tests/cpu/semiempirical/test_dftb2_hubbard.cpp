/// @file tests/cpu/semiempirical/test_dftb2_hubbard.cpp
/// @brief Unit tests of the +U term of DFTB2 (src/cpu/semiempirical/dftb2_hubbard.cpp).

#include <array>
#include <numeric>

#include <gtest/gtest.h>

#include "atomiverse/core/plan.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/units/frame.h"

#include "cpu/semiempirical/dftb2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"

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

namespace
{
// Distorted ammonia, in angstrom.
constexpr double kAmmonia[][3] = {{0, 0, 0}, {.95, .02, -.33}, {-.45, .84, -.38}, {-.48, -.79, -.37}};

void fill_ammonia(cpu::Frame& frame)
{
    frame.box = cpu::Box::cubic(12.);
    for (int a = 0; a < 4; ++a)
    {
        frame.span(kAtom_atomic_number)[a] = a == 0 ? 7 : 1;
        frame.span(kAtom_x)[a] = kAmmonia[a][0];
        frame.span(kAtom_y)[a] = kAmmonia[a][1];
        frame.span(kAtom_z)[a] = kAmmonia[a][2];
    }
}
} // namespace

TEST(DFTB2, CalcForcesWithOrbitalHubbardBlocks)
{
    // DFTB+ 26.1, neutral restricted NH3, mio-1-1 N=p H=s, 0 K, SCC 1e-10 e.
    // OrbitalPotential Functional=FLL, N Shells={2} or {1 2}, UJ=2 eV.
    // results.tag Mermin energy [Ha] and forces [Ha/Bohr], detailed.out
    // Energy DFTB+U [Ha], l-shell populations and gross charges [e].
    // Zero uses no OrbitalPotential (the parser rejects UJ=0).
    struct Pin
    {
        const char* block;
        double uj;
        bool shell_scc;
        double energy, correction;
        double populations[5];
        double charges[4];
        double forces[4][3];
    };
    constexpr Pin pins[] = {{"p",
                             2,
                             false,
                             -3.45303224565159,
                             .0412330359,
                             {1.46137794, 4.07427006, .82053312, .82551222, .81830666},
                             {-.53564799, .17946688, .17448778, .18169334},
                             {{-.004019124626, .027879266226, -.006054575700},
                              {.014809884989, -.004366838359, .001234670483},
                              {-.001065026948, -.001752146010, .008552888417},
                              {-.009725733415, -.021760281858, -.003732983199}}},
                            {"sp",
                             2,
                             false,
                             -3.44179229541368,
                             .0525694982,
                             {1.47693770, 4.06367679, .81882184, .82411354, .81645012},
                             {-.54061449, .18117816, .17588646, .18354988},
                             {{-.004333277926, .027872890197, .004266653959},
                              {.015545119937, -.004350236478, -.002220166871},
                              {-.001255667459, -.001220980302, .005263097075},
                              {-.009956174551, -.022301673417, -.007309584163}}},
                            {"sp",
                             2,
                             true,
                             -3.43811652329212,
                             .0527474509,
                             {1.47287591, 4.03273868, .83039198, .83624481, .82774862},
                             {-.50561459, .16960802, .16375519, .17225138},
                             {{-.004373577873, .027846327407, .005749767534},
                              {.015494941123, -.004409455998, -.002719689717},
                              {-.001270745015, -.001208452293, .004784956883},
                              {-.009850618235, -.022228419116, -.007815034700}}},
                            {"sp",
                             0,
                             false,
                             -3.49446071573982,
                             0,
                             {1.46511005, 4.05284733, .82639213, .83160258, .82404791},
                             {-.51795738, .17360787, .16839742, .17595209},
                             {{-.004383003665, .027899481146, .005646220390},
                              {.015192780569, -.004420796989, -.002698019582},
                              {-.001115593879, -.001494993949, .004837918905},
                              {-.009694183025, -.021983690208, -.007786119712}}}};
    cpu::Frame frame(4);
    fill_ammonia(frame);
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    for (const auto& pin : pins)
    {
        SCOPED_TRACE(::testing::Message() << pin.block << " U-J=" << pin.uj << " shell SCC=" << pin.shell_scc);
        method.set_hubbard_correction({{7, {pin.block, pin.uj}}});
        method.set_shell_resolved_scc(pin.shell_scc);
        method.calc_forces(frame);
        EXPECT_LE(method.last_scc_residual(), method.tol());
        EXPECT_NEAR(method.last_energy(), pin.energy * units::kHartreeInEv, 1e-5);
        EXPECT_NEAR(method.last_e_u(), pin.correction * units::kHartreeInEv, 1e-5);
        const auto& p = method.last_shell_populations();
        ASSERT_EQ(p.size(), 5u);
        for (std::size_t i = 0; i < p.size(); ++i)
            EXPECT_NEAR(p[i], pin.populations[i], 1e-5);
        const std::array components{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
        for (int a = 0; a < 4; ++a)
        {
            EXPECT_NEAR(frame.span(kAtom_charge)[a], pin.charges[a], 1e-5);
            for (int k = 0; k < 3; ++k)
                EXPECT_NEAR(components[k][a], pin.forces[a][k] * units::kHartreePerBohrInEvPerAngstrom, 1e-4);
        }
        // Molecular virial in the chosen box from the signed oracle forces.
        const auto stress = method.calc_stress(frame);
        constexpr int axes[][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
        for (std::size_t k = 0; k < stress.size(); ++k)
        {
            const auto [i, j] = axes[k];
            double virial = 0;
            for (int a = 0; a < 4; ++a)
                virial += kAmmonia[a][i] * pin.forces[a][j];
            EXPECT_NEAR(stress[k], virial * units::kHartreePerBohrInEvPerAngstrom / frame.box.volume(), 1e-5);
        }
    }
}

TEST(DFTB2, CalcForcesWithThermalOrbitalHubbardBlocks)
{
    // DFTB+ 26.1, neutral restricted NH3 above, mio-1-1 N=p H=s, SCC 1e-10 e.
    // Fermi 20000 K, kBT in Ha, coordinates times 1.8897261245650618 Bohr/angstrom.
    // FLL UJ = 2 eV / (27.211386245988 eV/Ha), Shells={1}, {2} or {1 2}.
    // For N:s alone, atomic SCC in 26.1 gives 8.1962 input electrons with N
    // first and 6.6552 with N last. Pin s with H under atomic SCC and with
    // N under ShellResolvedSCC. Both conserve 8 electrons in either order.
    // The last row omits OrbitalPotential.
    // results.tag Mermin energy [Ha], filling [e], forces [Ha/Bohr].
    // detailed.out TS and Energy DFTB+U [Ha] and l-shell populations [e].
    struct Pin
    {
        double free_energy, ts, correction;
        double populations[5], occupations[7], forces[4][3];
        void read(atv_test::Reference& in) { in(free_energy, ts, correction, populations, occupations, forces); }
    };
    const auto pins = atv_test::Reference::load<std::array<Pin, 6>>("dftb2_fll_fermi");
    cpu::Frame frame(4);
    fill_ammonia(frame);
    constexpr double temperature = 20000.;
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 1, temperature};
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    auto check = [&](const Pin& pin) {
        method.calc_forces(frame);
        EXPECT_LE(method.last_scc_residual(), method.tol());
        EXPECT_NEAR(method.last_energy(), pin.free_energy * units::kHartreeInEv, 1e-5);
        EXPECT_NEAR(method.last_e_u(), pin.correction * units::kHartreeInEv, 1e-5);
        EXPECT_NEAR(method.last_entropy() * units::kB_ev_per_k * temperature, pin.ts * units::kHartreeInEv, 1e-5);
        const auto occ = method.last_occupations();
        ASSERT_EQ(occ.size(), 7u);
        EXPECT_NEAR(std::accumulate(occ.begin(), occ.end(), 0.), 8., 1e-9);
        EXPECT_NEAR(method.last_electron_count(), 8., 1e-9);
        for (std::size_t i = 0; i < occ.size(); ++i)
            EXPECT_NEAR(occ[i], pin.occupations[i], 1e-5);
        const std::array components{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
        for (int a = 0; a < 4; ++a)
        {
            for (int k = 0; k < 3; ++k)
                EXPECT_NEAR(components[k][a], pin.forces[a][k] * units::kHartreePerBohrInEvPerAngstrom, 1e-4);
        }
    };
    auto check_block = [&](const Pin& pin, int z, const char* block, double uj, bool shell_scc) {
        SCOPED_TRACE(::testing::Message() << z << block << " U-J=" << uj << " shell SCC=" << shell_scc);
        method.set_shell_resolved_scc(shell_scc);
        method.set_hubbard_correction({{z, {block, uj}}});
        check(pin);
        const auto& p = method.last_shell_populations();
        ASSERT_EQ(p.size(), 5u);
        EXPECT_NEAR(std::accumulate(p.begin(), p.end(), 0.), 8., 1e-9);
        for (std::size_t j = 0; j < p.size(); ++j)
            EXPECT_NEAR(p[j], pin.populations[j], 1e-5);
    };
    check_block(pins[0], 1, "s", 2., false);
    check_block(pins[1], 7, "p", 2., false);
    check_block(pins[2], 7, "sp", 2., false);
    check_block(pins[3], 7, "sp", 2., true);
    check_block(pins[4], 7, "s", 2., true);
    check_block(pins[5], 7, "sp", 0., false);
    method.set_hubbard_correction({});
    check(pins.back());

    // For the order-dependent reference case, the single-orbital FLL
    // functional fixes the correction from the observed s population.
    method.set_hubbard_correction({{7, {"s", 2.}}});
    method.calc_forces(frame);
    const auto& populations = method.last_shell_populations();
    ASSERT_EQ(populations.size(), 5u);
    const double s = populations.front();
    EXPECT_NEAR(method.last_e_u(), s * (1. - s / 2.), 1e-12);
    EXPECT_NEAR(std::accumulate(populations.begin(), populations.end(), 0.), 8., 1e-9);
    EXPECT_NEAR(method.last_electron_count(), 8., 1e-9);
}

TEST(DFTB2, SetHubbardCorrectionRejectsConflictingModelsInEitherOrder)
{
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    const std::map<int, std::pair<std::string, double>> p{{7, {"p", 2.}}};
    std::array<double, 96> u{};
    u[7] = 1.;
    const std::vector<DftbOnsiteIntegral> rows{{7, {0, 1, 1, 1}, {0, 1, 1, 2}}};
    method.set_hubbard_correction(p);
    EXPECT_THROW(method.set_spin({}, false, u), std::invalid_argument);
    EXPECT_THROW(method.set_onsite_correction(rows), std::invalid_argument);
    EXPECT_THROW(method.set_range_separation(.3), std::invalid_argument);
    EXPECT_EQ(method.hubbard_correction(), p);
    method.set_hubbard_correction({});
    method.set_range_separation(.3);
    EXPECT_THROW(method.set_hubbard_correction(p), std::invalid_argument);
    method.set_range_separation(std::nullopt);
    method.set_spin({}, false, u);
    EXPECT_THROW(method.set_hubbard_correction(p), std::invalid_argument);
    method.set_spin({});
    method.set_onsite_correction(rows);
    EXPECT_THROW(method.set_hubbard_correction(p), std::invalid_argument);
}

TEST(DFTB2, CalcForcesRecoversDegenerateMoleculeWithInactiveHubbardBlocks)
{
    // DFTB+ 26.1, neutral restricted O2 along x at 1.21 angstrom, mio-1-1 O=p,
    // Fermi 0 K, SCC 1e-10 e. Without OrbitalPotential the two pi* levels
    // coincide. Rotating their orbitals must not prevent charge convergence.
    // Controls use FLL Shells={2} or {1 2}, UJ=2 eV. results.tag Mermin
    // energy [eV], first x force [eV/angstrom], detailed.out s population [e].
    struct Pin
    {
        double energy, fx, s;
    };
    constexpr Pin plain[] = {{-176.2425831120, -0.436135312, 1.79452451}, {-176.2414010127, -0.443717255, 1.79458872}};
    constexpr Pin p[] = {{-174.2852807421, -0.179756514, 1.79219336}, {-174.2840716765, -0.187509026, 1.79225968}};
    constexpr Pin sp[] = {{-174.2622880075, -0.410746534, 1.79545815}, {-174.2611166263, -0.418268619, 1.79552209}};
    auto frame = qm::make_o2(1.21);
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    for (bool shell : {false, true})
    {
        method.set_shell_resolved_scc(shell);
        auto check = [&](int z, const char* block, double u, const Pin& pin) {
            SCOPED_TRACE(::testing::Message() << "shell SCC=" << shell << " Z=" << z << " " << block << " U-J=" << u);
            method.set_hubbard_correction({{z, {block, u}}});
            ASSERT_NO_THROW(method.calc_forces(frame));
            EXPECT_LE(method.last_scc_residual(), method.tol());
            EXPECT_NEAR(method.last_energy(), pin.energy, 1e-5);
            if (u == 0. || z != 8)
            {
                EXPECT_DOUBLE_EQ(method.last_e_u(), 0.);
            }
            const auto& populations = method.last_shell_populations();
            ASSERT_EQ(populations.size(), 4u);
            for (std::size_t a = 0; a < 2; ++a)
            {
                EXPECT_NEAR(populations[2 * a], pin.s, 1e-5);
                EXPECT_NEAR(populations[2 * a + 1], 6. - pin.s, 1e-5);
                EXPECT_NEAR(frame.span(kAtom_charge)[a], 0., 1e-5);
                EXPECT_NEAR(frame.span(kAtom_fx)[a], a == 0 ? pin.fx : -pin.fx, 1e-4);
                EXPECT_NEAR(frame.span(kAtom_fy)[a], 0., 1e-4);
                EXPECT_NEAR(frame.span(kAtom_fz)[a], 0., 1e-4);
            }
        };
        check(8, "p", 2., p[shell]);
        check(8, "sp", 2., sp[shell]);
        for (const char* block : {"s", "p", "sp"})
            check(8, block, 0., plain[shell]);
        check(7, "p", 2., plain[shell]); // No nitrogen in this frame.
    }
}
