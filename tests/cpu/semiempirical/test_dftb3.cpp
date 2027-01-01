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
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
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

TEST(DFTB3, BuildRejectsInvalidChargedOccupations)
{
    auto frame = qm::make_h2();
    cpu::Context ctx;
    for (int charge : {1, -1, 2, 4, -4, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()})
    {
        SCOPED_TRACE(charge);
        DFTB3 method{DftbSkSet::ThreeOb, charge};
        EXPECT_THROW(method.build({ctx, frame}), std::invalid_argument);
    }
    EXPECT_THROW(DFTB3(DftbSkSet::ThreeOb, DftbBoundary::lattice, 1), std::invalid_argument);
    EXPECT_THROW(DFTB3(DftbSkSet::MioSketch, -1), std::invalid_argument);
    DFTB3 filled{DftbSkSet::ThreeOb, -2};
    EXPECT_NO_THROW(filled.build({ctx, frame}));
    EXPECT_THROW((void)filled.td_casida(frame, 1), std::invalid_argument);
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
        EXPECT_NEAR(occ[0], pin.bonding, 1e-5);
        EXPECT_NEAR(occ[1], pin.antibonding, 1e-5);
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
    }
    frame.span(kAtom_x)[1] = 0.;
    EXPECT_THROW(method.launch({ctx, frame}), std::invalid_argument);
    EXPECT_TRUE(method.last_occupations().empty());
    EXPECT_TRUE(std::isnan(method.last_internal_energy()));
    method.destroy({ctx, frame});
}
