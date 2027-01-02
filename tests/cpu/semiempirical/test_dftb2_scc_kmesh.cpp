/// @file tests/cpu/semiempirical/test_dftb2_scc_kmesh.cpp
/// @brief Unit tests of the k-point charge loop of DFTB2 (src/cpu/semiempirical/dftb2_scc_kmesh.cpp).

#include "../../../src/cpu/semiempirical/dftb_molecular_rows.h"
#include "cpu/semiempirical/dftb2_predictor_probe.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numbers>
#include <numeric>
#include <span>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/dftb2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(DFTB2, LastElectronCountAtZeroTemperatureIsPerCell)
{
    // DFTB+ 26.1, mio-1-1 and 3ob-3-1, neutral H2 at 0 K, lengths in A.
    // dftbp_get_ref_charges gives 1 e per H, independent of k-point weights.
    auto frame = qm::make_h2(.74);
    frame.box = cpu::Box::orthorhombic(3., 20., 20.);
    for (auto sk : {DftbSkSet::MioSketch, DftbSkSet::ThreeOb})
    {
        SCOPED_TRACE(sk == DftbSkSet::MioSketch ? "mio" : "3ob");
        for (bool folded : {false, true})
        {
            DFTB2 method{sk};
            method.set_k_points({.mesh = {3, 1, 1}, .time_reversal = folded});
            EXPECT_EQ(method.last_electron_count(), 0.);
            method.calc_stress(frame);
            EXPECT_TRUE(method.last_occupations().empty());
            EXPECT_NEAR(method.last_electron_count(), 2., 1e-10);
        }
    }
}

TEST(DFTB2, SetKPointsShiftsAnEvenMeshToGamma)
{
    // With hopping along x, two points sample 0 and 1/2 with Γ and ±1/4
    // without. Three points contain Γ either way.
    auto f = qm::make_h2(0.74);
    f.box = cpu::Box::orthorhombic(3.0, 20.0, 20.0);
    const auto energy = [&](int n, bool gamma, bool folded) {
        DFTB2 d{DftbSkSet::MioSketch};
        d.set_k_points({.mesh = {n, 1, 1}, .gamma_centered = gamma, .time_reversal = folded});
        d.calc_energy(f);
        return d.last_energy();
    };
    EXPECT_GT(std::abs(energy(2, true, true) - energy(2, false, true)), 1e-4);
    EXPECT_NEAR(energy(2, true, true), energy(2, true, false), 1e-10);
    EXPECT_DOUBLE_EQ(energy(3, true, true), energy(3, false, true));
}

TEST(TrialCharges, ScreenReusesOrbitalsAndRebuildsTheResponseForEachGeometry)
{
    namespace se = ATV::cpu::semiempirical::internal;
    se::Dftb2Filling filling({.mesh = {3, 1, 1}}, 2, 1.);
    const std::vector<std::vector<double>> levels(2, {0., 0.});
    for (std::size_t k = 0; k < levels.size(); ++k)
        filling.set_spectrum(k, levels[k]);
    const auto mu = filling.fill(1);
    ASSERT_TRUE(mu);
    se::dftb2::TrialCharges trial;
    trial.prepare(2, 2, 2);
    const auto* storage = trial.orbitals(0)->data();
    ASSERT_NE(storage, nullptr);
    for (double separation : {1., 2.})
    {
        const double u[] = {10., 10.};
        const double x[] = {0., separation};
        const double zeros[] = {0., 0.};
        const auto frame = qm::make_h2(separation);
        const se::MolecularRows rows(true, frame, nullptr);
        const se::GammaLattice gam(2, u, x, zeros, zeros, frame.box, false, 10., 1e-10, rows.list());
        trial.reset();
        for (std::size_t k = 0; k < levels.size(); ++k)
        {
            auto* basis = trial.orbitals(k);
            ASSERT_NE(basis, nullptr);
            ASSERT_EQ(basis->size(), 4u);
            basis->fill(0.);
            (*basis)(0, 0) = (*basis)(1, 1) = 1.;
        }
        EXPECT_EQ(trial.orbitals(0)->data(), storage);
        // Each site has slope 1/2 at half filling and kT = 1 eV.
        // The fixed-count projection preserves this eigenvalue on (1,-1).
        for (double residual : {1., .25})
        {
            std::vector<double> out{residual, -residual};
            trial.screen(filling, *mu, levels, {0, 1, 2}, gam, std::array{0., 0.}, out);
            const double expected = residual / (1. + .5 * (u[0] - gam.pair(0, 1)));
            EXPECT_NEAR(out[0], expected, 1e-12);
            EXPECT_NEAR(out[1], -expected, 1e-12);
            EXPECT_EQ(trial.orbitals(0), nullptr);
        }
    }
}

namespace
{
// DFTB+ 26.1, mio-1-1 C(s,p), neutral restricted SCC, no dispersion,
// max 300 iterations, tolerance 1e-9 e, Ewald 1e-11, Fermi 3000 K (kBT in Ha),
// IndependentKFilling=No. Per mesh: detailed.out Total energy, results.tag
// mermin_energy, gross_atomic_charges, forces, stress and filling.
// Converted with 27.211386245988 eV/Ha and 1.8897261245650618 bohr/angstrom.
struct GraphiteRow
{
    electronic::MonkhorstPack mesh;
    std::vector<int> weights;
    double internal{}, free{};
    std::array<double, 36> seed{};
    std::array<double, 36> charges{};
    std::array<std::array<double, 3>, 36> forces{};
    std::array<double, 9> stress{};
    std::vector<double> occupations{};
};

struct ThermalGraphite
{
    cpu::Frame frame{36};
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 1, 3000.};
    std::array<GraphiteRow, 5> rows{{
        {{}, {1}},
        {{.mesh = {3, 1, 1}}, {2, 1}},
        {{.mesh = {3, 1, 1}, .time_reversal = false}, {1, 1, 1}},
        {{.mesh = {2, 2, 2}}, {1, 1, 1, 1}},
        {{.mesh = {2, 2, 2}, .time_reversal = false}, {1, 1, 1, 1, 1, 1, 1, 1}},
    }};

    ThermalGraphite()
    {
        atv_test::Reference in("dftb2_fermi_periodic");
        // Separate DFTB+ 26.1 results.tag gross_atomic_charges for the same
        // inputs with SCCTolerance = 1e-12 e. A single update must meet the
        // original 1e-9 e threshold even at Gamma.
        atv_test::Reference seeds("dftb2_fermi_periodic_seed");
        for (auto& row : rows)
        {
            seeds(row.seed);
            row.occupations.resize(row.weights.size() * 144);
            std::span occupations(row.occupations);
            in(row.internal, row.free, row.charges, row.forces, row.stress, occupations);
        }

        constexpr double a = 2.46;
        constexpr double c = 6.70;
        constexpr double height = a * std::numbers::sqrt3 / 2;
        auto cell = Mat3::diagonal(3 * a, 3 * height, c);
        cell(0, 1) = -3 * a / 2;
        frame.box = cpu::Box(cell);
        constexpr double basis[][3] = {{0, 0, 0}, {1. / 3, 2. / 3, 0}, {1. / 3, 2. / 3, .5}, {2. / 3, 1. / 3, .5}};
        int atom = 0;
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                for (const auto& site : basis)
                {
                    const double t = atom + 1;
                    frame.span(kAtom_atomic_number)[atom] = 6;
                    frame.span(kAtom_x)[atom] = a * (i + site[0] - (j + site[1]) / 2) + .011 * std::sin(t * 1.3);
                    frame.span(kAtom_y)[atom] = height * (j + site[1]) + .011 * std::sin(t * 2.1);
                    frame.span(kAtom_z)[atom] = c * site[2] + .011 * std::sin(t * 3.7);
                    ++atom;
                }
            }
        }
        method.set_convergence(1e-9);
        method.set_max_iter(1);
        method.set_predictor(0);
        method.set_ewald(12., 1e-11);
    }
};
} // namespace

TEST(DFTB2, CalcEnergySharesOneChemicalPotentialAcrossTheMeshOnThermalGraphite)
{
    auto [frame, method, rows] = ThermalGraphite{};
    std::array<double, 5> energies{};
    for (std::size_t i = 0; i < rows.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto& row = rows[i];
        method.set_k_points(row.mesh);
        internal::Dftb2PredictorProbe::seed(method, frame, row.seed);
        EXPECT_TRUE(method.last_occupations().empty());
        const auto result = method.calc_energy(frame);
        ASSERT_EQ(method.last_scc_iterations(), 1);
        ASSERT_TRUE(result.converged);
        energies[i] = method.last_energy();
        EXPECT_NEAR(method.last_internal_energy(), row.internal, 1e-5);
        EXPECT_NEAR(energies[i], row.free, 1e-5);
        EXPECT_NEAR(frame.meta.get(kEnergy), row.free, 1e-5);
        EXPECT_NEAR(result.energy_ha * 27.211386245988, row.free, 1e-5);
        EXPECT_NEAR(method.last_internal_energy() - energies[i],
                    3000 * (1.380649e-23 / 1.602176634e-19) * method.last_entropy(), 1e-12);
        const auto charges = method.last_charges();
        ASSERT_EQ(charges.size(), row.charges.size());
        for (std::size_t a = 0; a < charges.size(); ++a)
            EXPECT_NEAR(charges[a], row.charges[a], 1e-5) << a;
        const auto occ = method.last_occupations();
        ASSERT_EQ(occ.size(), row.occupations.size());
        for (std::size_t j = 0; j < occ.size(); ++j)
            EXPECT_NEAR(occ[j], row.occupations[j], 1e-5) << j;
        double electrons = 0;
        double deviation = 0;
        for (std::size_t k = 0; k < row.weights.size(); ++k)
        {
            const auto point = occ.subspan(144 * k, 144);
            const double count = std::accumulate(point.begin(), point.end(), 0.);
            electrons += row.weights[k] * count;
            deviation = std::max(deviation, std::abs(count - 144));
        }
        EXPECT_NEAR(electrons / std::accumulate(row.weights.begin(), row.weights.end(), 0), 144., 1e-9);
        EXPECT_NEAR(method.last_electron_count(), 144., 1e-9);
        if (row.weights.size() == 2)
        {
            EXPECT_GT(deviation, 1e-3);
        }
    }
    EXPECT_NEAR(energies[1], energies[2], 1e-9);
    EXPECT_NEAR(energies[3], energies[4], 1e-9);
    method.set_k_points({});
    internal::Dftb2PredictorProbe::seed(method, frame, rows.front().seed);
    EXPECT_TRUE(method.last_occupations().empty());
    method.calc_energy(frame);
    ASSERT_EQ(method.last_scc_iterations(), 1);
    EXPECT_EQ(method.last_occupations().size(), 144u);
    EXPECT_NEAR(method.last_energy(), energies[0], 1e-9);
}

TEST(DFTB2, CalcForcesMatchesMerminGradientOnThermalGraphite)
{
    auto [frame, method, rows] = ThermalGraphite{};
    for (const auto& row : rows)
    {
        SCOPED_TRACE(row.weights.size());
        method.set_k_points(row.mesh);
        internal::Dftb2PredictorProbe::seed(method, frame, row.seed);
        method.calc_forces(frame);
        ASSERT_EQ(method.last_scc_iterations(), 1);
        EXPECT_NEAR(frame.meta.get(kEnergy), row.free, 1e-5);
        for (int a = 0; a < frame.nlocal(); ++a)
        {
            EXPECT_NEAR(frame.span(kAtom_fx)[a], row.forces[a][0], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fy)[a], row.forces[a][1], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fz)[a], row.forces[a][2], 1e-4);
        }
    }
}

TEST(DFTB2, CalcStressMatchesAllTensorComponentsOnThermalGraphite)
{
    auto [frame, method, rows] = ThermalGraphite{};
    constexpr std::array voigt{0, 3, 4, 3, 1, 5, 4, 5, 2};
    for (const auto& row : rows)
    {
        SCOPED_TRACE(row.weights.size());
        method.set_k_points(row.mesh);
        internal::Dftb2PredictorProbe::seed(method, frame, row.seed);
        const auto stress = method.calc_stress(frame);
        ASSERT_EQ(method.last_scc_iterations(), 1);
        EXPECT_NEAR(frame.meta.get(kEnergy), row.free, 1e-5);
        for (std::size_t i = 0; i < voigt.size(); ++i)
            EXPECT_NEAR(stress[voigt[i]], row.stress[i], 1e-5);
    }
}

TEST(DFTB2, BandsKeepConvergedChargesAndDegenerateLevelsOffMesh)
{
    // DFTB+ 26.1, CO along x in a 4.25 x 12 x 12 A cell, input lengths
    // multiplied by 1.8897261245650618 Bohr/A. C,O through p, 0 K, SCC
    // 1e-10 e, Ewald 1e-15. mio-1-1 folded 3x1x1 and 3ob-3-1 Gamma.
    // Seed one update with results.tag gross_atomic_charges. Klines with
    // ReadInitialCharges, MaxSCCIterations=1, ConvergentSccOnly=No.
    // band.out rounds to 1e-4 eV, so use the same run's results.tag
    // eigenvalues times 27.211386245988 eV/Ha without a Fermi shift.
    constexpr std::array<std::array<double, 3>, 3> path{{{0, 0, 0}, {.17, 0, 0}, {.5, 0, 0}}};
    auto check = [&](DftbSkSet sk, double q, const std::array<double, 24>& expected) {
        auto frame = qm::make_h2(1.15);
        frame.span(kAtom_atomic_number)[0] = 6;
        frame.span(kAtom_atomic_number)[1] = 8;
        frame.box = cpu::Box::orthorhombic(4.25, 12., 12.);
        DFTB2 method(sk);
        if (sk == DftbSkSet::MioSketch)
            method.set_k_points({.mesh = {3, 1, 1}});
        method.set_ewald(10., 1e-15);
        method.set_convergence(1e-10);
        method.set_max_iter(1);
        method.set_predictor(0);
        const std::array charges{q, -q};
        cpu::semiempirical::internal::Dftb2PredictorProbe::seed(method, frame, charges);
        method.calc_energy(frame);
        const auto before = std::array{method.last_charges()[0], method.last_charges()[1]};
        EXPECT_NEAR(before[0], q, 1e-5);
        EXPECT_NEAR(method.last_charges()[1], -q, 1e-5);
        const auto values = method.bands(path);
        ASSERT_EQ(values.size(), expected.size());
        for (std::size_t i = 0; i < values.size(); ++i)
            EXPECT_NEAR(values[i], expected[i], 1e-5) << i;
        EXPECT_TRUE(std::ranges::equal(method.last_charges(), before));
        EXPECT_EQ(method.last_scc_iterations(), 1);
    };
    check(DftbSkSet::MioSketch, .0310414290244465,
          {-26.119493683, -13.710907865, -10.997596985, -10.997596985, -9.420073929,  -1.396323476,
           -1.396323476,  40.963117939,  -26.119701955, -13.764503471, -10.991798900, -10.991798900,
           -9.334990008,  -1.407032513,  -1.407032513,  40.852215043,  -26.120297933, -13.907910718,
           -10.975153462, -10.975153462, -9.100907757,  -1.437716919,  -1.437716919,  40.535118125});
    check(DftbSkSet::ThreeOb, .0521713514514457,
          {-25.696432271, -13.489921061, -10.806477039, -10.806477039, -9.305327227,  -1.387921865,
           -1.387921865,  41.244118377,  -25.696369710, -13.563253614, -10.797991878, -10.797991878,
           -9.188722885,  -1.404338143,  -1.404338143,  41.070209118,  -25.696182819, -13.754953561,
           -10.773578226, -10.773578226, -8.871980099,  -1.451420240,  -1.451420240,  40.573589639});
}

TEST(DFTB2, BandsResolveBothSpinChannelsOfPeriodicHydrogen)
{
    // DFTB+ 26.1, one H per 2.2 x 12 x 12 A cell (1.8897261245650618 Bohr/A).
    // mio-1-1, Gamma, 0 K, 1e-10 e SCC, Ewald 1e-11, one unpaired electron,
    // Wss=-0.072 Ha. Klines, ReadInitialCharges, MaxSCCIterations=1.
    // results.tag eigenvalues (27.211386245988 eV/Ha), interleaved by point.
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0.;
    frame.box = cpu::Box::orthorhombic(2.2, 12., 12.);
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 2);
    method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    method.set_ewald(10., 1e-11);
    method.set_convergence(1e-10);
    method.set_max_iter(1);
    method.calc_energy(frame);
    constexpr std::array<std::array<double, 3>, 3> path{{{0, 0, 0}, {.17, 0, 0}, {.5, 0, 0}}};
    constexpr std::array expected{-9.626655062, -5.708215442, -9.038762205, -5.120322586, -7.069283421, -3.150843802};
    const auto values = method.bands(path);
    ASSERT_EQ(values.size(), expected.size());
    for (std::size_t i = 0; i < values.size(); ++i)
        EXPECT_NEAR(values[i], expected[i], 1e-5) << i;
    method.set_spin(basis_data::kDftbSpinConstantsLdaHa);
    EXPECT_THROW((void)method.bands(path), std::logic_error);
}

namespace
{
void set_formamide(cpu::Frame& frame)
{
    auto cell = Mat3::diagonal(5.17, 5.26, 4.19);
    cell(0, 1) = .73;
    cell(0, 2) = -.47;
    cell(1, 2) = .61;
    frame.box = cpu::Box(cell);
    constexpr int z[] = {6, 8, 7, 1, 1, 1};
    constexpr double xyz[][3] = {{0, 0, 0},         {1.21, .04, -.03}, {-.68, 1.17, .10},
                                 {-.55, -.93, .04}, {-.21, 2.02, .36}, {-1.67, 1.13, -.11}};
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        frame.span(kAtom_atomic_number)[a] = z[a];
        frame.span(kAtom_x)[a] = 2.2 + xyz[a][0];
        frame.span(kAtom_y)[a] = 1.7 + xyz[a][1];
        frame.span(kAtom_z)[a] = 1.8 + xyz[a][2];
    }
}

// DFTB+ 26.1 (nompi 101), 3ob-3-1 v3.1.0 H(s), C/N/O(sp), neutral
// restricted atomic SCC, no damping, third order or dispersion. Lengths
// in A times 1.8897261245650618 bohr/A, energies in Ha times 27.211386245988
// eV/Ha. MaxSCCIterations=300, SCCTolerance=1e-9 e, EwaldTolerance below.
// IndependentKFilling=No, kBT in Ha. File order: CO then formamide, each
// at 3000 and 20000 K, each at Gamma, full (-1/3,0,1/3) and folded (-1/3,0)
// along x. Each row starts with detailed.out Total energy [eV], results.tag
// mermin_energy [eV], detailed.out TS/kBT, then results.tag gross_atomic_charges
// [e] at 1e-12 e (separate seed) and 1e-9 e, forces [eV/A] by atom, stress
// [eV/A^3] and filling [e] by point, band fastest (checked against band.out).
//
// Only the formamide starting guesses use a second 1e-12 e run. The
// pair cutoffs in shortgammafuncs.F90 expGammaCutoff (1e-10 Ha) omit
// enough screening to move the first update beyond 1e-9 e. Restore
// the tail with AtomSitePotential Gross Vext[A] = sum(B,T) q[B] S_AB(R)
// in Ha, using the first run's gross charges and expGamma over images
// T in [-6,6]^3 beyond each pair cutoff. The sign follows gamma = 1/R - S
// and electron excess = -q. All expected outputs use the original,
// field-free 1e-9 e run.
struct ThreeObRow
{
    electronic::MonkhorstPack mesh;
    std::vector<int> weights;
    double internal{}, free{}, entropy{};
    std::vector<double> seed, charges, occupations;
    std::vector<std::array<double, 3>> forces;
    std::array<double, 9> stress{};

    void read(atv_test::Reference& in, int atoms, int bands)
    {
        seed.resize(atoms);
        charges.resize(atoms);
        forces.resize(atoms);
        occupations.resize(weights.size() * bands);
        std::span q0(seed);
        std::span q(charges);
        std::span occ(occupations);
        std::span f(forces);
        in(internal, free, entropy, q0, q, f, stress, occ);
    }
};

template <class Check>
void check_thermal_three_ob(Check check)
{
    atv_test::Reference in("dftb2_3ob_periodic_fermi");
    auto co = qm::make_h2(1.15);
    co.span(kAtom_atomic_number)[0] = 6;
    co.span(kAtom_atomic_number)[1] = 8;
    co.box = cpu::Box::orthorhombic(4.25, 12., 12.);
    cpu::Frame formamide(6);
    set_formamide(formamide);
    for (auto* frame : {&co, &formamide})
    {
        SCOPED_TRACE(frame->nlocal());
        const int bands = frame == &co ? 8 : 15;
        for (double temperature : {3000., 20000.})
        {
            SCOPED_TRACE(temperature);
            DFTB2 method{DftbSkSet::ThreeOb, DftbBoundary::lattice, 0, 1, temperature};
            method.set_predictor(0);
            method.set_convergence(1e-9);
            method.set_max_iter(1);
            method.set_ewald(frame == &co ? 10. : 12., frame == &co ? 1e-15 : 1e-12);
            std::array<ThreeObRow, 3> rows{{
                {{}, {1}},
                {{.mesh = {3, 1, 1}, .time_reversal = false}, {1, 1, 1}},
                {{.mesh = {3, 1, 1}}, {2, 1}},
            }};
            for (auto& row : rows)
                row.read(in, frame->nlocal(), bands);
            check(method, *frame, rows, bands, frame == &co ? 10 : 18);
        }
    }
}
} // namespace

TEST(DFTB2, CalcEnergySharesThermalThreeObFillingAcrossPoints)
{
    check_thermal_three_ob([](DFTB2& method, cpu::Frame& frame, const auto& rows, int bands, int target) {
        std::vector<double> full;
        double full_energy = 0.;
        for (int index : {0, 1, 2, 0})
        {
            SCOPED_TRACE(index);
            const auto& row = rows[index];
            method.set_k_points(row.mesh);
            EXPECT_TRUE(method.last_occupations().empty());
            EXPECT_EQ(method.last_electron_count(), 0.);
            internal::Dftb2PredictorProbe::seed(method, frame, row.seed);
            const auto result = method.calc_energy(frame);
            ASSERT_TRUE(result.converged);
            ASSERT_EQ(method.last_scc_iterations(), 1);
            EXPECT_NEAR(method.last_internal_energy(), row.internal, 1e-5);
            EXPECT_NEAR(method.last_energy(), row.free, 1e-5);
            EXPECT_NEAR(frame.meta.get(kEnergy), row.free, 1e-5);
            EXPECT_NEAR(method.last_entropy(), row.entropy, 1e-5);
            const double kt = method.electronic_temperature() * (1.380649e-23 / 1.602176634e-19);
            EXPECT_NEAR(method.last_energy(), method.last_internal_energy() - kt * method.last_entropy(), 1e-12);
            const auto q = method.last_charges();
            ASSERT_EQ(q.size(), row.charges.size());
            EXPECT_NEAR(std::accumulate(q.begin(), q.end(), 0.), 0., 1e-9);
            for (std::size_t a = 0; a < q.size(); ++a)
                EXPECT_NEAR(q[a], row.charges[a], 1e-5) << a;

            const auto occ = method.last_occupations();
            ASSERT_EQ(occ.size(), row.occupations.size());
            double fractional = 0.;
            for (std::size_t j = 0; j < occ.size(); ++j)
            {
                EXPECT_GE(occ[j], 0.);
                EXPECT_LE(occ[j], 2.);
                EXPECT_NEAR(occ[j], row.occupations[j], 1e-5) << j;
                fractional = std::max(fractional, std::min(occ[j], 2. - occ[j]));
            }
            EXPECT_GT(fractional, 1e-7);
            double total = 0.;
            double deviation = 0.;
            for (std::size_t k = 0; k < row.weights.size(); ++k)
            {
                const auto point = occ.subspan(k * bands, bands);
                const double count = std::accumulate(point.begin(), point.end(), 0.);
                total += row.weights[k] * count;
                deviation = std::max(deviation, std::abs(count - target));
            }
            EXPECT_NEAR(total / std::accumulate(row.weights.begin(), row.weights.end(), 0), target, 1e-9);
            EXPECT_NEAR(method.last_electron_count(), target, 1e-9);
            if (index != 0 && method.electronic_temperature() == 20000.)
            {
                EXPECT_GT(deviation, 1e-4);
            }
            if (index == 1)
            {
                full.assign(occ.begin(), occ.end());
                full_energy = method.last_energy();
            }
            if (index == 2)
            {
                EXPECT_NEAR(method.last_energy(), full_energy, 1e-9);
                for (std::size_t j = 0; j < full.size(); ++j)
                    EXPECT_NEAR(full[j], occ[j % occ.size()], 1e-9) << j;
            }
        }
    });
}

TEST(DFTB2, CalcForcesMatchesThermalThreeObMerminGradient)
{
    check_thermal_three_ob([](DFTB2& method, cpu::Frame& frame, const auto& rows, int, int) {
        for (const auto& row : rows)
        {
            SCOPED_TRACE(row.weights.size());
            method.set_k_points(row.mesh);
            internal::Dftb2PredictorProbe::seed(method, frame, row.seed);
            method.calc_forces(frame);
            ASSERT_EQ(method.last_scc_iterations(), 1);
            EXPECT_NEAR(frame.meta.get(kEnergy), row.free, 1e-5);
            for (int a = 0; a < frame.nlocal(); ++a)
            {
                EXPECT_NEAR(frame.span(kAtom_fx)[a], row.forces[a][0], 1e-4) << a;
                EXPECT_NEAR(frame.span(kAtom_fy)[a], row.forces[a][1], 1e-4) << a;
                EXPECT_NEAR(frame.span(kAtom_fz)[a], row.forces[a][2], 1e-4) << a;
            }
        }
    });
}

TEST(DFTB2, CalcStressMatchesThermalThreeObMerminTensor)
{
    check_thermal_three_ob([](DFTB2& method, cpu::Frame& frame, const auto& rows, int, int) {
        constexpr std::array voigt{0, 3, 4, 3, 1, 5, 4, 5, 2};
        for (const auto& row : rows)
        {
            SCOPED_TRACE(row.weights.size());
            method.set_k_points(row.mesh);
            internal::Dftb2PredictorProbe::seed(method, frame, row.seed);
            const auto stress = method.calc_stress(frame);
            ASSERT_EQ(method.last_scc_iterations(), 1);
            EXPECT_NEAR(frame.meta.get(kEnergy), row.free, 1e-5);
            for (std::size_t i = 0; i < voigt.size(); ++i)
                EXPECT_NEAR(stress[voigt[i]], row.stress[i], 1e-5) << i;
        }
    });
}

TEST(DFTB2, CalcStressThreeObFormamideFullAndFoldedMeshes)
{
    // DFTB+ 26.1, 3ob-3-1 H(s), C/N/O(sp), neutral SCC at 0 K, tolerance
    // 1e-11 e, EwaldTolerance 1e-12, ThirdOrderFull=No, no dispersion.
    // KPointsAndWeights: Gamma and (+/-1/3,0,0) with equal weights, or
    // Gamma and (-1/3,0,0) with weights 1:2. Both give these results.tag
    // values (extrapolated0_energy, gross_atomic_charges, forces, stress).
    // Lengths below in A times 1.8897261245650618 for the Bohr input.
    // Converted with 27.211386245988 eV/Ha. Seed a single density update
    // with the printed charges, checking its output to the absolute limits.
    constexpr double energy = -232.62988385196;
    constexpr std::array charges{0.47168235942271,   -0.54853790887724, -0.38440818021702,
                                 0.0063454735275118, 0.22577993002368,  0.22913832612034};
    constexpr double forces[][3] = {{0.59992837298107, 1.4291095898033, 0.36700160327034},
                                    {2.3147942816155, -0.72948160969617, -0.011020963567233},
                                    {-1.8415003541866, -0.36461521141354, -0.2044405984193},
                                    {-1.090277807357, -1.3483744621821, -0.23874374913987},
                                    {0.16933846815921, 0.54841057836484, -0.24916012323599},
                                    {-0.15228296121214, 0.46495111512368, 0.33636383109205}};
    constexpr std::array tensor{0.036231358933746,   -0.010391068753382, -0.0025464370785499,
                                -0.010391068692726,  0.0081983341529318, 0.0011184415965099,
                                -0.0025464371240874, 0.0011184413229751, 0.0035711469112718};
    constexpr std::array voigt{0, 3, 4, 3, 1, 5, 4, 5, 2};
    cpu::Frame frame(6);
    set_formamide(frame);
    DFTB2 method{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    method.set_predictor(0);
    method.set_convergence(1e-7);
    method.set_max_iter(1);
    method.set_ewald(12., 1e-12);
    for (bool folded : {false, true})
    {
        SCOPED_TRACE(folded);
        method.set_k_points({.mesh = {3, 1, 1}, .time_reversal = folded});
        internal::Dftb2PredictorProbe::seed(method, frame, charges);
        const auto stress = method.calc_stress(frame);
        ASSERT_EQ(method.last_scc_iterations(), 1);
        EXPECT_NEAR(method.last_energy(), energy, 1e-5);
        for (std::size_t a = 0; a < charges.size(); ++a)
            EXPECT_NEAR(frame.span(kAtom_charge)[a], charges[a], 1e-5) << a;
        for (std::size_t i = 0; i < voigt.size(); ++i)
            EXPECT_NEAR(stress[voigt[i]], tensor[i], 1e-5) << i;
        internal::Dftb2PredictorProbe::seed(method, frame, charges);
        method.calc_forces(frame);
        ASSERT_EQ(method.last_scc_iterations(), 1);
        for (int a = 0; a < frame.nlocal(); ++a)
        {
            EXPECT_NEAR(frame.span(kAtom_fx)[a], forces[a][0], 1e-4) << a;
            EXPECT_NEAR(frame.span(kAtom_fy)[a], forces[a][1], 1e-4) << a;
            EXPECT_NEAR(frame.span(kAtom_fz)[a], forces[a][2], 1e-4) << a;
        }
    }
}

TEST(DFTB2, CalcEnergyAppliesHubbardOnceToWeightedDiamondPopulations)
{
    // DFTB+ 26.1, mio-1-1, distorted diamond, 0 K, SCC 1e-10 e, Ewald 1e-11.
    // KPointsAndWeights x = -1/3, 0, 1/3 or -1/3, 0 with weights 2:1.
    // results.tag gross_atomic_charges q and mermin_energy (27.211386245988 eV/Ha).
    // At U_C = 4 eV the equal-filling contribution is sum(4 - q^2/4) eV.
    constexpr std::array charges{-0.00126669073677, -0.00090415609107, -0.00126654224564, 0.00387757142279,
                                 0.00518005237146,  -0.00022159104943, 0.00166745898094,  -0.00706610265225};
    constexpr double basis[][3] = {{0, 0, 0},       {0, .5, .5},     {.5, 0, .5},     {.5, .5, 0},
                                   {.25, .25, .25}, {.25, .75, .75}, {.75, .25, .75}, {.75, .75, .25}};
    cpu::Frame frame(8);
    constexpr double a = 3.567;
    frame.box = cpu::Box::cubic(a);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const double t = i + 1;
        frame.span(kAtom_atomic_number)[i] = 6;
        frame.span(kAtom_x)[i] = a * basis[i][0] + .032 * std::sin(.71 * t);
        frame.span(kAtom_y)[i] = a * basis[i][1] + .034 * std::cos(.43 * t);
        frame.span(kAtom_z)[i] = a * basis[i][2] + .031 * std::sin(.37 * t);
    }
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::lattice};
    method.set_max_iter(1);
    method.set_predictor(0);
    method.set_ewald(12., 1e-11);
    method.set_convergence(1e-8);
    std::array<double, 96> u{};
    u[6] = 4.;
    for (bool folded : {true, false})
    {
        SCOPED_TRACE(folded);
        method.set_k_points({.mesh = {3, 1, 1}, .time_reversal = folded});
        method.set_spin({}, false, u);
        internal::Dftb2PredictorProbe::seed(method, frame, charges);
        method.calc_energy(frame);
        ASSERT_EQ(method.last_scc_iterations(), 1);
        EXPECT_NEAR(method.last_energy(), -341.393198527551, 1e-5);
        EXPECT_NEAR(method.last_e_u(), 31.999975336509, 1e-5);
        ASSERT_EQ(method.last_charges().size(), charges.size());
        for (std::size_t i = 0; i < charges.size(); ++i)
            EXPECT_NEAR(method.last_charges()[i], charges[i], 1e-5);

        // The same reference at x_0 +/- 1e-4 A. The +U part of the force
        // is nonzero here. Halving the displacement from 2e-4 A changes
        // every corrected force component by less than 1e-6 eV/A.
        constexpr std::array plus{-0.00126734699975, -0.00090223225435, -0.00126705879443, 0.00387757043124,
                                  0.00519489106701,  -0.00020599017373, 0.00165281866077,  -0.00708265193674};
        constexpr std::array minus{-0.00126603219117, -0.00090607666466, -0.00126602365103, 0.00387757452557,
                                   0.00516521170069,  -0.00023719398317, 0.00168209661714,  -0.00704955635336};
        constexpr double h = 1e-4;
        const auto x = frame.span(kAtom_x)[0];
        frame.span(kAtom_x)[0] = x + h;
        internal::Dftb2PredictorProbe::seed(method, frame, plus);
        method.calc_energy(frame);
        const double ep = method.last_energy();
        frame.span(kAtom_x)[0] = x - h;
        internal::Dftb2PredictorProbe::seed(method, frame, minus);
        method.calc_energy(frame);
        EXPECT_NEAR((method.last_energy() - ep) / (2 * h), -1.4373126453, 1e-4);
        frame.span(kAtom_x)[0] = x;
    }
}

TEST(DFTB2, CalcEnergyFillsHubbardMeshAtOneChemicalPotential)
{
    // DFTB+ 26.1, mio-1-1 C(p), neutral singlet, 0 K, IndependentKFilling = No,
    // SCC 1e-10 e, Ewald 1e-11. KPointsAndWeights x = +/-3/8, +/-1/8 with
    // equal weights, or just the negative pair. band.out has seven occupied
    // bands at |x| = 3/8 and five at |x| = 1/8. Six at each changes the charges.
    // results.tag gross_atomic_charges and mermin_energy (27.211386245988 eV/Ha)
    // plus sum(4 - q^2/4) eV at U_C = 4 eV. Coordinates in angstroms.
    constexpr double xyz[][3] = {{0., 0., 0.}, {1.21, .24, 0.}, {2.62, -.16, .14}};
    constexpr std::array charges{.04489597901763, -.02242751634063, -.02246846267701};
    constexpr std::array plus{.04487832395404, -.02242601584353, -.02245230811051};
    constexpr std::array minus{.04491363158583, -.02242901782225, -.02248461376359};
    cpu::Frame frame(3);
    frame.box = cpu::Box::orthorhombic(3.84, 18., 18.);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 6;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }

    std::array<double, 96> u{};
    u[6] = 4.;
    const auto check_mesh = [&](bool folded) {
        SCOPED_TRACE(folded);
        DFTB2 method{DftbSkSet::MioSketch};
        method.set_k_points({.mesh = {4, 1, 1}, .time_reversal = folded});
        method.set_spin({}, false, u);
        method.set_ewald(12., 1e-11);
        method.set_predictor(0);
        method.set_max_iter(1);
        // One density update from each external seed, allowing for the
        // angstrom-to-bohr conversion difference in the two sets of charges.
        method.set_convergence(1e-7);
        const auto energy = [&](double dx, std::span<const double> seed) {
            frame.span(kAtom_x)[1] = xyz[1][0] + dx;
            internal::Dftb2PredictorProbe::seed(method, frame, seed);
            method.calc_energy(frame);
            return method.last_energy();
        };
        EXPECT_NEAR(energy(0., charges), -124.942241191917, 1e-5);
        EXPECT_NEAR(method.last_e_u(), 11.999244131441, 1e-5);
        ASSERT_EQ(method.last_charges().size(), charges.size());
        for (std::size_t i = 0; i < charges.size(); ++i)
            EXPECT_NEAR(method.last_charges()[i], charges[i], 1e-5);

        // Halving the reference step from 2e-4 A changes every force by < 1e-6 eV/A.
        constexpr double h = 1e-4;
        const double ep = energy(h, plus);
        const double em = energy(-h, minus);
        EXPECT_NEAR((em - ep) / (2 * h), 13.2843452704, 1e-4);
    };
    EXPECT_NO_THROW(check_mesh(true));
    EXPECT_NO_THROW(check_mesh(false));
}

TEST(DFTB2, CalcStressIncludesWeightedHubbardResponseOnFullAndFoldedMeshes)
{
    // DFTB+ 26.1, mio-1-1 O:p H:s, 0 K, SCC and Ewald 1e-11, Anderson 0.3.
    // KPointsAndWeights x = -1/3, 0, 1/3 or -1/3, 0 with weights 2:1.
    // Positions and cell in A times 1.8897261245650618 Bohr/A. Add U n (1-n/N)/2
    // from gross charges to the Mermin energy (27.211386245988 eV/Ha).
    // The uncorrected strain derivative verifies Ha/Bohr^3 for the API tensor
    // despite the Pa label in the 26.1 header.
    // Stress = dftbp_get_stress_tensor plus the equal-filling term differentiated
    // at symmetric strains +/-5e-5, holding fractional coordinates and k fixed.
    // Forces from corrected energies at +/-1e-4 A.
    constexpr double xyz[][3] = {{1.64, 1.71, 1.5}, {2.41, 1.77, 2.07}, {.90, 1.62, 2.11}};
    constexpr double forces[][3] = {{-.15505469974, -.02640603493, .31995967831},
                                    {.39840296756, .06792941939, -.11844044791},
                                    {-.24334826939, -.04152338524, -.20151924785}};
    constexpr std::array stress{7.93964281651e-3, -1.41789923793e-4, -3.32788183364e-3,
                                4.12795512725e-4, 7.55504176396e-4,  2.44799818443e-5};
    auto frame = qm::make_water();
    auto cell = Mat3::diagonal(3.35, 5.45, 5.8);
    cell(0, 1) = .77;
    cell(0, 2) = -.36;
    cell(1, 2) = .53;
    frame.box.set_cell(cell);
    for (int a = 0; a < 3; ++a)
    {
        frame.span(kAtom_x)[a] = xyz[a][0];
        frame.span(kAtom_y)[a] = xyz[a][1];
        frame.span(kAtom_z)[a] = xyz[a][2];
    }
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::lattice};
    method.set_convergence(1e-11);
    method.set_ewald(10., 1e-11);
    std::array<double, 96> u{};
    u[1] = 1.;
    u[8] = 4.;
    method.set_spin({}, false, u);
    for (bool folded : {false, true})
    {
        SCOPED_TRACE(folded);
        method.set_k_points({.mesh = {3, 1, 1}, .time_reversal = folded});
        ASSERT_TRUE(method.provides_system_stress());
        const auto tensor = method.calc_stress(frame);
        EXPECT_NEAR(method.last_energy(), -108.15653370163251, 1e-5);
        EXPECT_NEAR(method.last_e_u(), 2.78261124952213, 1e-5);
        for (std::size_t i = 0; i < tensor.size(); ++i)
            EXPECT_NEAR(tensor[i], stress[i], 1e-5) << i;
        method.calc_forces(frame);
        for (int a = 0; a < 3; ++a)
        {
            EXPECT_NEAR(frame.span(kAtom_fx)[a], forces[a][0], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fy)[a], forces[a][1], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fz)[a], forces[a][2], 1e-4);
        }
    }
}
