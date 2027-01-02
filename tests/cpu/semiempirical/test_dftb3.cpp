/// @file tests/cpu/semiempirical/test_dftb3.cpp
/// @brief Unit tests of `cpu::semiempirical::DFTB3` (cpu/semiempirical/dftb3.h):
///        k-point validation, launch errors and Hubbard derivatives.
///        Table pins: basis_data/test_dftb_3ob_hubbard_derivs.cpp.

#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_hubbard_derivs.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"

#include "cpu/record/mrec_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/wrapped_molecule.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

namespace
{

int count_substr(const std::string& hay, const std::string& needle)
{
    int n = 0;
    for (std::size_t p = 0; (p = hay.find(needle, p)) != std::string::npos; p += needle.size())
        ++n;
    return n;
}

} // namespace

TEST(DFTB3, BuildRejectsOddMolecularOccupation)
{
    auto frame = qm::make_h2();
    frame.span(kAtom_atomic_number)[0] = 8;
    cpu::Context ctx;
    DFTB3 method{DftbSkSet::ThreeOb};
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    qm::expect_throw_has<std::invalid_argument>([&] { method.build({ctx, frame}); }, {"even electron count"});
}

TEST(DFTB3, BuildRejectsMissingDerivativesBeforeLatticeSetup)
{
    auto f = qm::make_h2();
    cpu::Context ctx;
    DFTB3 d3{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    qm::expect_throw_has<std::invalid_argument>([&] { d3.build({ctx, f}); }, {"Z=1", "set_hubbard_derivatives"});
    d3.set_k_points(electronic::MonkhorstPack{{3, 1, 1}});
    qm::expect_throw_has<std::invalid_argument>([&] { d3.build({ctx, f}); }, {"Z=1", "set_hubbard_derivatives"});
}

// ── launch(): Hubbard derivatives ──────────────────────────────────────

TEST(DFTB3, LaunchRejectsUnsetHubbardDerivatives)
{
    auto f = qm::make_water();
    cpu::Context ctx;
    DFTB3 d3{DftbSkSet::MioSketch};
    d3.build({ctx, f});
    qm::expect_throw_has<std::invalid_argument>([&] { d3.launch({ctx, f, 0, 0}); },
                                                {"Z=8", "set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa)"});
}

TEST(DFTB3, LaunchRejectsHubbardDerivativesMissingElement)
{
    auto f = qm::make_fluorine_atom();
    cpu::Context ctx;
    DFTB3 d3{DftbSkSet::MioSketch};
    d3.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    d3.build({ctx, f});
    qm::expect_throw_has<std::invalid_argument>([&] { d3.launch({ctx, f, 0, 0}); }, {"Z=9"});
}

// ── Construction and the mixed-set warning ─────────────────────────────

TEST(DFTB3, SetHubbardDerivativesRejectsNonfiniteValue)
{
    DFTB3 d3{DftbSkSet::ThreeOb};
    auto derivatives = basis_data::k3obHubbardDerivsHa;
    derivatives[1] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(d3.set_hubbard_derivatives(derivatives), std::invalid_argument);
    EXPECT_FALSE(d3.hubbard_du_ha().has_value());
}

TEST(DFTB3, HubbardDuHaDistinguishesAnExplicitSecondOrderTable)
{
    DFTB3 d3{DftbSkSet::ThreeOb};
    EXPECT_FALSE(d3.hubbard_du_ha().has_value());
    const std::array<double, 96> zeros{};
    d3.set_hubbard_derivatives(zeros);
    EXPECT_EQ(d3.hubbard_du_ha(), zeros);
}

TEST(DFTB3, ConstructorDerivesBoundaryAndMixingFromSkSet)
{
    const DFTB3 threeob{DftbSkSet::ThreeOb};
    EXPECT_EQ(threeob.boundary(), DftbBoundary::cluster);
    EXPECT_EQ(threeob.mix_beta(), 0.65);
    const DFTB3 mio{DftbSkSet::MioSketch};
    EXPECT_EQ(mio.boundary(), DftbBoundary::lattice);
    EXPECT_EQ(mio.mix_beta(), 0.3);
    EXPECT_THROW(DFTB3(DftbSkSet::MioSketch, DftbBoundary::cluster), std::invalid_argument);
}

TEST(DFTB3, LaunchWarnsOnceForMioSketchAndReturnsEnergy)
{
    auto f = qm::make_h2();
    cpu::Context ctx;
    DFTB3 d3{DftbSkSet::MioSketch};
    d3.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);

    const std::string path = atv_test::fresh_tmp_store("atv_test_dftb3_sk_set.log");
    LogConfig lc;
    lc.console = false;
    lc.logfile = path;
    log_init(lc);

    d3.build({ctx, f});
    d3.launch({ctx, f, 0, 0});
    EXPECT_NEAR(d3.last_electron_count(), 2., 1e-9); // Neutral H2, one valence electron per H.
    const double e1 = d3.last_energy();
    EXPECT_TRUE(std::isfinite(e1));
    d3.launch({ctx, f, 0, 0});
    EXPECT_TRUE(std::isfinite(d3.last_energy()));
    logger().flush();

    std::ifstream in(path);
    ASSERT_TRUE(in.good());
    const std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    EXPECT_EQ(count_substr(content, "supersedes the MIO parameter set"), 1);
    std::remove(path.c_str());
}

TEST(DFTB3, CalcForcesOfAWrappedMoleculeEqualTheWholeOnes)
{
    for (const auto boundary : {DftbBoundary::cluster, DftbBoundary::lattice})
    {
        DFTB3 method{DftbSkSet::ThreeOb, boundary};
        method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
        // Two equal atoms exchange no charge: the first cycle is the solution.
        method.set_max_iter(1);
        atv_test::expect_wrap_changes_nothing(qm::make_h2(), [&](cpu::Frame& f) { method.calc_forces(f); }, 1e-9);
    }
}

TEST(DFTB3, SetHydrogenDampingChangesOnlyThreeObScreening)
{
    DFTB3 method(DftbSkSet::ThreeOb);
    EXPECT_EQ(method.hydrogen_damping(), 4.);
    method.set_hydrogen_damping(3.5);
    EXPECT_EQ(method.hydrogen_damping(), 3.5);
    method.set_hydrogen_damping(std::nullopt);
    EXPECT_FALSE(method.hydrogen_damping());
    DFTB3 mio(DftbSkSet::MioSketch);
    EXPECT_FALSE(mio.hydrogen_damping());
    EXPECT_THROW(mio.set_hydrogen_damping(4.), std::invalid_argument);
}

TEST(DFTB3, SetHydrogenDampingRejectsInvalidExponentBeforeMutation)
{
    DFTB3 method(DftbSkSet::ThreeOb, DftbBoundary::lattice);
    EXPECT_EQ(method.hydrogen_damping(), 4.);
    for (double bad : {0., -1., std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        EXPECT_THROW(method.set_hydrogen_damping(bad), std::invalid_argument);
        EXPECT_EQ(method.hydrogen_damping(), 4.);
    }
}

TEST(DFTB3, SetKPointsRequiresPeriodicThreeObAndNonnegativeWeights)
{
    DFTB3 cluster{DftbSkSet::ThreeOb};
    DFTB3 mio{DftbSkSet::MioSketch};
    const electronic::MonkhorstPack points{{3, 1, 1}};
    EXPECT_THROW(cluster.set_k_points(points), std::invalid_argument);
    EXPECT_THROW(mio.set_k_points(points), std::invalid_argument);
    DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    EXPECT_EQ(method.as_neighbor_consumer(), nullptr);
    method.set_k_points(points);
    EXPECT_GT(method.neighbor_cutoff(), 0.);
    EXPECT_EQ(method.neighbor_list_mode(), cpu::NeighborListMode::Full);
    const electronic::KPointList negative{{{0, 0, 0}, {.25, 0, 0}}, {-1., -2.}};
    EXPECT_THROW(method.set_k_points(negative), std::invalid_argument);
    EXPECT_EQ(std::get<electronic::MonkhorstPack>(method.k_points()).mesh, points.mesh);
    const electronic::KPointList valid{{{.25, 0, 0}, {-.25, 0, 0}}, {1., 2.}};
    method.set_k_points(valid);
    for (const auto& weights :
         std::vector<std::vector<double>>{{-1., 2.}, {0., 0.}, {1.}, {1., std::numeric_limits<double>::infinity()}})
    {
        qm::expect_throw_has<std::invalid_argument>(
            [&] { method.set_k_points(electronic::KPointList{negative.points, weights}); }, {"weight"});
        const auto& saved = std::get<electronic::KPointList>(method.k_points());
        EXPECT_EQ(saved.points, valid.points);
        EXPECT_EQ(saved.weights, valid.weights);
    }
    method.set_k_points(electronic::KPointList{{{0., 0., 0.}}, {5.}});
    EXPECT_EQ(method.as_neighbor_consumer(), nullptr);
}

TEST(DFTB3, LastElectronCountPerCellUsesNormalizedWeights)
{
    // Neutral H2, 3ob-3-1, 0 K. One valence electron per H, independent of
    // the k quadrature. Symmetry makes the initial charges stationary.
    auto frame = qm::make_h2();
    frame.box = cpu::Box::cubic(4.);
    DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_max_iter(1);
    EXPECT_EQ(method.last_electron_count(), 0.);
    method.calc_energy(frame);
    EXPECT_NEAR(method.last_electron_count(), 2., 1e-9);
    method.set_k_points(electronic::KPointList{{{0, 0, 0}, {.25, 0, 0}}, {1, 3}});
    method.calc_stress(frame);
    EXPECT_NEAR(method.last_electron_count(), 2., 1e-9);
    frame.span(kAtom_atomic_number)[0] = 8;
    EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
    EXPECT_EQ(method.last_electron_count(), 0.);
}

TEST(DFTB3, LastElectronCountSurvivesPreparationUntilFailure)
{
    // H2+ has one alpha electron and an empty beta channel. By symmetry
    // the initial charge of +0.5 e on each H is already stationary.
    auto frame = qm::make_h2(1.06);
    DFTB3 ion{DftbSkSet::ThreeOb, 1, 2};
    ion.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    ion.set_max_iter(1);
    ion.calc_energy(frame);
    cpu::Context ctx;
    ion.build({ctx, frame});
    EXPECT_NEAR(ion.last_electron_count(), 1., 1e-9);
    ion.destroy({ctx, frame});
    frame.span(kAtom_atomic_number)[0] = 8;
    EXPECT_THROW(ion.build({ctx, frame}), std::runtime_error);
    EXPECT_EQ(ion.last_electron_count(), 0.);
}

TEST(DFTB3, BuildRejectsInvalidChargedOccupations)
{
    auto frame = qm::make_h2();
    cpu::Context ctx;
    for (int charge : {1, -1, 2, 4, -4, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()})
    {
        SCOPED_TRACE(charge);
        DFTB3 method{DftbSkSet::ThreeOb, charge};
        EXPECT_THROW(method.build({ctx, frame}), std::invalid_argument);
        DFTB3 thermal{DftbSkSet::ThreeOb, charge, 300.};
        EXPECT_THROW(thermal.build({ctx, frame}), std::invalid_argument);
    }
    EXPECT_THROW(DFTB3(DftbSkSet::ThreeOb, DftbBoundary::lattice, 1), std::invalid_argument);
    EXPECT_THROW(DFTB3(DftbSkSet::MioSketch, -1), std::invalid_argument);
    DFTB3 filled{DftbSkSet::ThreeOb, -2};
    EXPECT_NO_THROW(filled.build({ctx, frame}));
    EXPECT_THROW((void)filled.td_casida(frame, 1), std::invalid_argument);
}

TEST(DFTB3, ConstructorDistinguishesIntegralMultiplicityFromTemperature)
{
    const auto check = []<class T, class... Args>(T multiplicity, Args... args) {
        // Report an ambiguous overload as a test failure without breaking the whole test executable.
        EXPECT_TRUE((std::is_constructible_v<DFTB3, Args..., T>)) << sizeof...(args) + 1 << " arguments";
        if constexpr (std::is_constructible_v<DFTB3, Args..., T>)
        {
            const DFTB3 spin(args..., multiplicity);
            EXPECT_EQ(spin.multiplicity(), 2);
            EXPECT_EQ(spin.electronic_temperature(), 0.);
            EXPECT_THROW(DFTB3(args..., T{0}), std::invalid_argument);
        }
    };
    const auto both = [&](auto multiplicity, const char* type) {
        SCOPED_TRACE(type);
        check(multiplicity, DftbSkSet::ThreeOb, 1);
        check(multiplicity, DftbSkSet::ThreeOb, DftbBoundary::cluster, -1);
    };
    both(2, "int");
    both(2U, "unsigned");
    both(2L, "long");
    both(2UL, "unsigned long");
    both(2LL, "long long");
    both(2ULL, "unsigned long long");

    const DFTB3 thermal(DftbSkSet::ThreeOb, 1, 2.);
    EXPECT_EQ(thermal.multiplicity(), 1);
    EXPECT_EQ(thermal.electronic_temperature(), 2.);
    EXPECT_NO_THROW(DFTB3(DftbSkSet::ThreeOb, DftbBoundary::cluster, -1, 0.));
}

TEST(DFTB3, ConstructorRejectsInvalidIonicTemperatures)
{
    for (double bad : {-1., std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        EXPECT_THROW(DFTB3(DftbSkSet::ThreeOb, -1, bad), std::invalid_argument);
    }
}

TEST(DFTB3, CalcForcesFillsTheOnlyOrbitalOfHydride)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0.;
    DFTB3 method{DftbSkSet::ThreeOb, -1};
    // The initial population is exact on one site. No partner can exert a force.
    method.set_max_iter(1);
    method.calc_forces(frame);
    EXPECT_EQ(method.last_orbital_energies().size(), 1u);
    EXPECT_FALSE(method.last_homo_lumo_gap());
    EXPECT_NEAR(method.last_electron_count(), 2., 1e-9); // H minus its charge of -1 e.
    EXPECT_NEAR(frame.span(kAtom_charge)[0], -1., 1e-12);
    for (const auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        EXPECT_EQ(frame.span(key)[0], 0.);
}

// DFTB+ 26.1 results.tag, H2 at 3.5 Å (Bohr input, 1.8897261245650618 Bohr/Å).
// 3ob-3-1 H(s), ThirdOrderFull, U' = -0.1857 Ha, DampXH 4, SCC tolerance
// 1e-10 e. Fermi width k_B T in Ha. E = 2 extrapolated0_energy - mermin_energy.
// The neutral input is the fixed point by symmetry. Only one SCC step is allowed.
TEST(DFTB3, CalcForcesUsesFermiOccupationsAcrossASmallGap)
{
    struct Pin
    {
        double kelvin, bonding, antibonding, internal, free_energy, ts, force;
    };
    constexpr Pin pins[]{
        {0., 2., 0., -13.037555729332, -13.037555729332, 0., .166279031452},
        {300., 1.466711272535, .533288727465, -13.009659550622, -13.069625084984, .059965534362, .077445147669},
        {10000., 1.015174559561, .984825440439, -12.986039796086, -15.374875024755, 2.388835228668, .002229307133}};
    for (const auto& pin : pins)
    {
        SCOPED_TRACE(pin.kelvin);
        auto frame = qm::make_h2(3.5);
        DFTB3 method(DftbSkSet::ThreeOb, pin.kelvin);
        method.set_convergence(1e-10);
        method.set_max_iter(1);
        method.calc_forces(frame);
        const auto occ = method.last_occupations();
        ASSERT_EQ(occ.size(), 2u);
        EXPECT_NEAR(occ[0], pin.bonding, 1e-6);
        EXPECT_NEAR(occ[1], pin.antibonding, 1e-6);
        // results.tag eigenvalues at 300 K (27.211386245988 eV/Ha).
        // Symmetry keeps the charge shift zero at all three temperatures.
        constexpr double bonding_ev = -6.518777864666051;
        constexpr double antibonding_ev = -6.466468154609345;
        const auto levels = method.last_orbital_energies();
        ASSERT_EQ(levels.size(), 2u);
        EXPECT_NEAR(levels[0], bonding_ev, 1e-5);
        EXPECT_NEAR(levels[1], antibonding_ev, 1e-5);
        const auto gap = method.last_homo_lumo_gap();
        ASSERT_TRUE(gap);
        EXPECT_NEAR(*gap, antibonding_ev - bonding_ev, 1e-5);
        EXPECT_NEAR(method.last_electron_count(), 2., 1e-12);
        EXPECT_NEAR(method.last_internal_energy(), pin.internal, 1e-5);
        EXPECT_NEAR(method.last_energy(), pin.free_energy, 1e-5);
        EXPECT_NEAR(method.last_entropy() * units::kB_ev_per_k * pin.kelvin, pin.ts, 1e-5);
        for (int a = 0; a < 2; ++a)
        {
            EXPECT_NEAR(frame.span(kAtom_charge)[a], 0., 1e-5);
            EXPECT_NEAR(frame.span(kAtom_fx)[a], a == 0 ? pin.force : -pin.force, 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fy)[a], 0., 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fz)[a], 0., 1e-4);
        }
    }
}

TEST(DFTB3, CalcStressClearsMolecularOrbitalsWhenRejectingACluster)
{
    auto frame = qm::make_h2(3.5);
    DFTB3 method(DftbSkSet::ThreeOb, 300.);
    method.set_max_iter(1);
    method.calc_energy(frame);
    ASSERT_TRUE(method.last_homo_lumo_gap());
    EXPECT_THROW(method.calc_stress(frame), std::invalid_argument);
    EXPECT_TRUE(method.last_orbital_energies().empty());
    EXPECT_TRUE(method.last_occupations().empty());
    EXPECT_FALSE(method.last_homo_lumo_gap());
    method.calc_forces(frame);
    EXPECT_TRUE(method.last_homo_lumo_gap());
}

TEST(DFTB3, LaunchRefreshesActiveThermalOrbitalsAndClearsFailedResults)
{
    auto frame = qm::make_h2();
    cpu::Context ctx;
    DFTB3 method(DftbSkSet::ThreeOb, 300.);
    method.set_max_iter(1);
    method.build({ctx, frame});
    for (double r : {.74, 3.5, .74})
    {
        frame.span(kAtom_x)[1] = r;
        method.launch({ctx, frame});
        ASSERT_EQ(method.last_occupations().size(), 2u);
        EXPECT_EQ(method.last_occupations()[1] > 0., r == 3.5);
        EXPECT_EQ(method.last_entropy() > 0., r == 3.5);
        const auto levels = method.last_orbital_energies();
        ASSERT_EQ(levels.size(), 2u);
        EXPECT_EQ(method.last_homo_lumo_gap(), levels[1] - levels[0]);
    }
    frame.span(kAtom_x)[1] = 0.;
    EXPECT_THROW(method.launch({ctx, frame}), std::invalid_argument);
    EXPECT_EQ(method.last_electron_count(), 0.);
    EXPECT_TRUE(method.last_occupations().empty());
    EXPECT_TRUE(method.last_orbital_energies().empty());
    EXPECT_FALSE(method.last_homo_lumo_gap());
    EXPECT_TRUE(std::isnan(method.last_internal_energy()));
    method.destroy({ctx, frame});
}

// DFTB+ 26.1 results.tag, neutral 3ob-3-1 NH2 doublet and CH2 triplet, 0 K.
// ThirdOrderFull, DampXH exponent 4, HubbardDerivs H/C/N = -.1857/-.1492/-.1535 Ha.
// Collinear spin, H Wss = -.072 Ha. NH2 uses N Wpp = -.026 Ha (atomic), CH2 uses
// C (ss,sp,ps,pp) = (-.031,-.025,-.025,-.023) Ha (shell resolved).
// Positions below in Å times 1.8897261245650618 for Bohr input. SCC 1e-10 e.
// mermin_energy [Ha], gross_atomic_charges and gross_atomic_spins [e], forces [Ha/Bohr].
// At stationarity dE/d(scale of all HubbardDerivs) = E3. Centered difference
// at 1 +/- .001 using 15-digit energies, with the same 1e-5 eV bound as E.
TEST(DFTB3, CalcForcesMatchesCollinearRadicals)
{
    struct Pin
    {
        int z;
        int multiplicity;
        bool resolved;
        double energy, cubic;
        double charge[3], spin[3], force[3][3];
    };
    constexpr Pin pins[] = {{7,
                             2,
                             false,
                             -3.04985357183780,
                             -.000921982785007103,
                             {-.455217402815795, .231068819216226, .224148583599568},
                             {1.11709404209929, -.056072985731416, -.0610210563678714},
                             {{-.00537742260212155, .0309230301842321, .00438736542159224},
                              {-.0296406387218650, .0100601762034699, .00161076555335609},
                              {.0350180613239865, -.0409832063877020, -.00599813097494833}}},
                            {6,
                             3,
                             true,
                             -2.29435586626138,
                             -.000170150044942474,
                             {-.332973767440010, .169925784140299, .163047983299710},
                             {2.09107193730231, -.0441481170772315, -.0469238202250748},
                             {{-.00843954491334131, .0307889763377205, .00438863713873058},
                              {.0127854252272727, -.0124339935815590, -.00183400058440852},
                              {-.00434588031393143, -.0183549827561615, -.00255463655432206}}}};
    for (const auto& pin : pins)
    {
        SCOPED_TRACE(pin.multiplicity);
        auto f = qm::make_water();
        f.span(kAtom_atomic_number)[0] = pin.z;
        f.span(kAtom_x)[1] = 1.07;
        f.span(kAtom_y)[1] = .05;
        f.span(kAtom_x)[2] = -.53;
        f.span(kAtom_y)[2] = .97;
        f.span(kAtom_z)[2] = .14;
        DFTB3 method{DftbSkSet::ThreeOb, 0, pin.multiplicity};
        method.set_spin(basis_data::kDftbSpinConstantsPbeHa, pin.resolved);
        method.set_convergence(1e-10);
        method.set_max_iter(300);
        method.calc_forces(f);
        EXPECT_LE(method.last_scc_residual(), 1e-10);
        // Neutral NH2 and CH2 have 5 + 2 and 4 + 2 valence electrons, respectively.
        EXPECT_NEAR(method.last_electron_count(), pin.z == 7 ? 7. : 6., 1e-9);
        EXPECT_NEAR(method.last_energy(), pin.energy * units::kHartreeInEv, 1e-5);
        EXPECT_NEAR(method.last_e3(), pin.cubic * units::kHartreeInEv, 1e-5);
        ASSERT_EQ(method.last_mulliken_spin().size(), 3U);
        for (int a = 0; a < 3; ++a)
        {
            EXPECT_NEAR(method.last_charges()[a], pin.charge[a], 1e-5);
            EXPECT_NEAR(method.last_mulliken_spin()[a], pin.spin[a], 1e-5);
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                EXPECT_NEAR(f.span(key)[a], pin.force[a][axis] * units::kHartreePerBohrInEvPerAngstrom, 1e-4);
                ++axis;
            }
        }
    }
}

TEST(DFTB3, CalcEnergyRejectsIncompatibleSpinAndMissingConstants)
{
    auto f = qm::make_h2();
    EXPECT_THROW(DFTB3(DftbSkSet::ThreeOb, 0, 0), std::invalid_argument);
    EXPECT_THROW(DFTB3(DftbSkSet::MioSketch, 0, 2), std::invalid_argument);
    DFTB3 triplet{DftbSkSet::ThreeOb, 0, 3};
    EXPECT_THROW(triplet.calc_energy(f), std::invalid_argument);
    auto bad = basis_data::kDftbSpinConstantsPbeHa;
    bad.front().w_ha[0][0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(triplet.set_spin(bad), std::invalid_argument);
    triplet.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    EXPECT_THROW((void)triplet.td_casida(f, 1), std::invalid_argument);
    triplet.calc_forces(f);
    // The beta channel is empty. Each H carries one alpha electron.
    ASSERT_EQ(triplet.last_mulliken_spin().size(), 2U);
    for (double moment : triplet.last_mulliken_spin())
        EXPECT_NEAR(moment, 1., 1e-10);
    f.span(kAtom_atomic_number)[0] = 8;
    EXPECT_THROW(triplet.calc_energy(f), std::runtime_error);
    EXPECT_EQ(triplet.last_electron_count(), 0.);
    EXPECT_TRUE(triplet.last_mulliken_spin().empty());
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 8;
    DFTB3 high_spin{DftbSkSet::ThreeOb, 0, 6};
    high_spin.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    EXPECT_THROW(high_spin.calc_energy(f), std::invalid_argument);
}

TEST(DFTB3, LaunchRequiresCompleteMolecularSpinList)
{
    auto f = qm::make_h2();
    DFTB3 method{DftbSkSet::ThreeOb, 0, 3};
    method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    cpu::Context ctx;
    method.build({ctx, f});
    EXPECT_THROW(method.launch({ctx, f, 0, 0}), std::runtime_error);
    cpu::FramePairs short_list(f, .5, cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = short_list.context().runtime.md.full_pair_list;
    EXPECT_THROW(method.launch({ctx, f, 0, 0}), std::runtime_error);
    cpu::FramePairs complete(f, 2., cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = complete.context().runtime.md.full_pair_list;
    EXPECT_NO_THROW(method.launch({ctx, f, 0, 0}));
    method.destroy({ctx, f});
}

// Symmetric H2+ has one alpha electron, shared equally by the two H sites.
// This is the initial charge and spin, so one density update suffices.
TEST(DFTB3, LaunchKeepsAnEmptyBetaChannelWhenTheGapCloses)
{
    auto frame = qm::make_h2();
    DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::cluster, 1, 2, 300.};
    method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    method.set_max_iter(1);
    cpu::Context ctx;
    method.build({ctx, frame});
    EXPECT_THROW(method.launch({ctx, frame}), std::runtime_error);
    for (double r : {.74, 3.5, .74})
    {
        frame.span(kAtom_x)[1] = r;
        cpu::FramePairs complete(frame, 4., cpu::NeighborListMode::Full);
        ctx.md.full_pair_list = complete.context().runtime.md.full_pair_list;
        method.launch({ctx, frame});
        const auto occ = method.last_occupations();
        ASSERT_EQ(occ.size(), 4u);
        EXPECT_NEAR(occ[0] + occ[1], 1., 1e-12);
        EXPECT_EQ(occ[1] > 0., r == 3.5);
        EXPECT_EQ(occ[2], 0.);
        EXPECT_EQ(occ[3], 0.);
        EXPECT_EQ(method.last_entropy() > 0., r == 3.5);
        EXPECT_NEAR(method.last_mulliken_spin()[0], .5, 1e-10);
    }
    method.destroy({ctx, frame});
}
