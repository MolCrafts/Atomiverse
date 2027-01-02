/// @file tests/cpu/semiempirical/test_dftb2.cpp
/// @brief Unit tests of `cpu::semiempirical::DFTB2` (cpu/semiempirical/dftb2.h):
///        construction, setters, admission of a Frame, the published energy and forces, and
///        the object layout the Python binding relies on. The physics is tested in the
///        test_dftb2_*.cpp file of each source file and in test_td_dftb2.cpp.

#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#ifdef ATV_HAS_EVALUATE
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#endif

#include "cpu/semiempirical/dftb2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/wrapped_molecule.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

// ── Construction ──────────────────────────────────────

TEST(DFTB2, ConstructorStoresIdentity)
{
    const DFTB2 d{DftbSkSet::MioSketch};
    EXPECT_EQ(d.sk_set(), DftbSkSet::MioSketch);
    EXPECT_EQ(d.boundary(), DftbBoundary::lattice);
    EXPECT_EQ(d.electronic_temperature(), 0);
    EXPECT_EQ(d.charge(), 0);
    EXPECT_EQ(d.multiplicity(), 1);
    const DFTB2 t{DftbSkSet::MioSketch, DftbBoundary::cluster, /*charge=*/-1, /*multiplicity=*/2};
    EXPECT_EQ(t.boundary(), DftbBoundary::cluster);
    EXPECT_EQ(t.charge(), -1);
    EXPECT_EQ(t.multiplicity(), 2);
}

TEST(DFTB2, ConstructorRejectsUnsupportedThreeObSystem)
{
    EXPECT_NO_THROW(DFTB2(DftbSkSet::ThreeOb, DftbBoundary::cluster));
    EXPECT_NO_THROW(DFTB2(DftbSkSet::ThreeOb, DftbBoundary::lattice));
    EXPECT_THROW(DFTB2(DftbSkSet::ThreeOb, DftbBoundary::lattice, 1), std::invalid_argument);
    EXPECT_THROW(DFTB2(DftbSkSet::ThreeOb, DftbBoundary::lattice, 0, 3), std::invalid_argument);
    EXPECT_NO_THROW(DFTB2(DftbSkSet::ThreeOb, DftbBoundary::lattice, 0, 1, 300));
    EXPECT_THROW(DFTB2(DftbSkSet::ThreeOb, DftbBoundary::lattice, 1, 1, 300), std::invalid_argument);
    EXPECT_THROW(DFTB2(DftbSkSet::ThreeOb, DftbBoundary::lattice, 0, 3, 300), std::invalid_argument);
    EXPECT_NO_THROW(DFTB2(DftbSkSet::ThreeOb, DftbBoundary::cluster, 1));
    EXPECT_NO_THROW(DFTB2(DftbSkSet::ThreeOb, DftbBoundary::cluster, -1));
    EXPECT_NO_THROW(DFTB2(DftbSkSet::ThreeOb, DftbBoundary::cluster, 0, 3));
}

TEST(DFTB2, ConstructorRejectsMultiplicityBelowOne)
{
    EXPECT_THROW(DFTB2(DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 0), std::invalid_argument);
}

TEST(DFTB2, ConstructorRejectsInvalidElectronicTemperature)
{
    for (double temperature : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(DFTB2(DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 1, temperature), std::invalid_argument);
    EXPECT_NO_THROW(DFTB2(DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3, 300));
    EXPECT_THROW(DFTB2(DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 3, 300), std::invalid_argument);
    EXPECT_NO_THROW(DFTB2(DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 1, 300));
}

TEST(DFTB2, SetSpinRejectsUnsupportedCombinations)
{
    std::array<double, 96> u{};
    u[8] = 1;
    DFTB2 thermal{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 1, 300};
    EXPECT_THROW(thermal.set_spin({}, false, u), std::invalid_argument);
    EXPECT_THROW(thermal.set_spin({}, true), std::invalid_argument);
    DFTB2 threeob{DftbSkSet::ThreeOb, DftbBoundary::cluster};
    EXPECT_THROW(threeob.set_spin({}, false, u), std::invalid_argument);
    DFTB2 lattice{DftbSkSet::MioSketch};
    qm::expect_throw_has<std::invalid_argument>([&] { lattice.set_spin(basis_data::kDftbSpinConstantsPbeHa, true); },
                                                {"boundary=cluster"});
}

TEST(DFTB2, SetSpinRejectsInvalidHubbardParameter)
{
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster};
    for (double value : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        std::array<double, 96> u{};
        u[8] = value;
        EXPECT_THROW(d.set_spin({}, false, u), std::invalid_argument);
    }
    EXPECT_TRUE(d.provides_system_stress());
}

TEST(DFTB2, SetSpinTakesEffectOnAPreparedMethod)
{
    auto f = qm::make_o2();
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3});
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    d.calc_energy(f);
    const double pbe = d.last_energy();
    d.set_spin(basis_data::kDftbSpinConstantsLdaHa);
    d.calc_energy(f);
    EXPECT_GT(std::abs(d.last_energy() - pbe), 1e-6);
}

TEST(DFTB2, LastElectronCountIncludesBothSpinsWithoutOrbitalOccupations)
{
    // DFTB+ 26.1, mio-1-1 and 3ob-3-1, 0 K, collinear PBE spin, distances in A.
    // dftbp_get_ref_charges gives H=1, N=5, O=6 e. Subtract the molecular charge.
    for (auto sk : {DftbSkSet::MioSketch, DftbSkSet::ThreeOb})
    {
        SCOPED_TRACE(sk == DftbSkSet::MioSketch ? "mio" : "3ob");
        for (int z : {7, 8})
        {
            SCOPED_TRACE(z);
            auto frame = qm::make_o2(z == 7 ? 1.15 : 1.21);
            frame.span(kAtom_atomic_number)[0] = z;
            DFTB2 method{sk, DftbBoundary::cluster, 0, z == 7 ? 2 : 3};
            method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
            method.set_convergence(1e-10);
            method.set_max_iter(300);
            method.calc_energy(frame);
            EXPECT_TRUE(method.last_occupations().empty());
            EXPECT_NEAR(method.last_electron_count(), z == 7 ? 11. : 12., 1e-10);
        }
    }
}

TEST(DFTB2, LastElectronCountClearsAfterFailedDoubletEvaluation)
{
    // DFTB+ 26.1, H2+ doublet at 1.06 A, 0 K. Two H reference charges of 1 e minus 1 e.
    for (auto sk : {DftbSkSet::MioSketch, DftbSkSet::ThreeOb})
    {
        SCOPED_TRACE(sk == DftbSkSet::MioSketch ? "mio" : "3ob");
        auto frame = qm::make_h2(1.06);
        DFTB2 ion{sk, DftbBoundary::cluster, 1, 2};
        ion.set_spin(basis_data::kDftbSpinConstantsPbeHa, true);
        EXPECT_EQ(ion.last_electron_count(), 0.);
        ion.calc_forces(frame);
        EXPECT_TRUE(ion.last_occupations().empty());
        EXPECT_NEAR(ion.last_electron_count(), 1., 1e-10);
        frame.span(kAtom_atomic_number)[0] = 8; // OH+ cannot be a doublet.
        EXPECT_THROW(ion.calc_forces(frame), std::runtime_error);
        EXPECT_EQ(ion.last_electron_count(), 0.);
    }
}

#ifdef ATV_HAS_EVALUATE
TEST(DFTB2, LastElectronCountClearsWhenMountedEvaluationRejectsSpecies)
{
    // DFTB+ 26.1, mio-1-1 and 3ob-3-1, H2 at 1.06 A. Each H contributes 1 e
    // to dftbp_get_ref_charges. Subtract 1 e for the doublet cation.
    for (auto sk : {DftbSkSet::MioSketch, DftbSkSet::ThreeOb})
    {
        SCOPED_TRACE(sk == DftbSkSet::MioSketch ? "mio" : "3ob");
        for (auto [charge, temperature] : {std::pair{0, 0.}, {0, 300.}, {1, 0.}})
        {
            SCOPED_TRACE(charge);
            SCOPED_TRACE(temperature);
            DFTB2 method{sk, DftbBoundary::cluster, charge, charge + 1, temperature};
            if (charge)
            {
                auto spin = basis_data::kDftbSpinConstantsPbeHa;
                std::erase_if(spin, [](const auto& row) { return row.z == 7; });
                method.set_spin(std::move(spin), true);
            }
            auto evaluate = [&](int z) {
                auto frame = qm::make_h2(1.06);
                frame.span(kAtom_atomic_number)[1] = z;
                cpu::Evaluate driver;
                driver.set_units("metal");
                if (charge && sk == DftbSkSet::ThreeOb)
                    driver.set_neighbor(cpu::NeighborList<>{5., 0.2});
                driver.set_evaluator_ref(method);
                driver.run(frame);
            };
            evaluate(1);
            EXPECT_NEAR(method.last_electron_count(), 2. - charge, 1e-10);
            // Switching H to O changes the electron parity at fixed multiplicity.
            qm::expect_throw_has<std::runtime_error>([&] { evaluate(8); }, {"multiplicity"});
            EXPECT_EQ(method.last_electron_count(), 0.);
            evaluate(1);
            EXPECT_NEAR(method.last_electron_count(), 2. - charge, 1e-10);
            if (charge)
            {
                // NH+ has the right parity but lacks nitrogen spin constants.
                qm::expect_throw_has<std::invalid_argument>([&] { evaluate(7); }, {"Z=7"});
                EXPECT_EQ(method.last_electron_count(), 0.);
            }
        }
    }
}
#endif

TEST(DFTB2, SetKPointsRejectsEmptyAxisAndClusterMesh)
{
    DFTB2 lattice{DftbSkSet::MioSketch};
    EXPECT_THROW(lattice.set_k_points({.mesh = {1, 0, 1}}), std::invalid_argument);
    EXPECT_EQ(lattice.k_points().mesh, (std::array<int, 3>{1, 1, 1}));
    DFTB2 cluster{DftbSkSet::MioSketch, DftbBoundary::cluster};
    EXPECT_THROW(cluster.set_k_points({.mesh = {1, 2, 1}}), std::invalid_argument);
    EXPECT_THROW(cluster.set_k_points({.offsets = std::array{1, 0, 0}}), std::invalid_argument);
    DFTB2 threeob{DftbSkSet::ThreeOb, DftbBoundary::cluster};
    EXPECT_THROW(threeob.set_k_points({.mesh = {2, 1, 1}}), std::invalid_argument);
    EXPECT_THROW(threeob.set_k_points({.offsets = std::array{0, 0, 1}}), std::invalid_argument);
}

TEST(DFTB2, SetKPointsClearsThermalConvergenceOnlyOnChange)
{
    auto frame = qm::make_h2();
    auto method = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 1, 3000});
    method.calc_stress(frame);
    ASSERT_TRUE(method.converged());
    method.set_k_points({});
    EXPECT_TRUE(method.converged());
    method.set_k_points({.mesh = {3, 1, 1}});
    EXPECT_FALSE(method.converged());
    EXPECT_TRUE(method.stop_reason().empty());
    EXPECT_EQ(method.last_scc_iterations(), 0);
}

TEST(DFTB2, SetDispersionRejectsInvalidParameters)
{
    DFTB2 d{DftbSkSet::MioSketch};
    EXPECT_THROW(d.set_dispersion(DftbD3{.cutoff = 0}), std::invalid_argument);
    EXPECT_THROW(d.set_dispersion(DftbD3{.s8 = std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
    EXPECT_FALSE(d.dispersion());
    DFTB2 thermal{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 1, 300};
    EXPECT_THROW(thermal.set_dispersion(DftbD3{.periodic = true}), std::invalid_argument);
}

TEST(DFTB2, SetEwaldRejectsInvalidValues)
{
    DFTB2 d{DftbSkSet::MioSketch};
    EXPECT_THROW(d.set_ewald(0), std::invalid_argument);
    EXPECT_THROW(d.set_ewald(std::numeric_limits<double>::infinity()), std::invalid_argument);
    EXPECT_THROW(d.set_ewald(10, 1), std::invalid_argument);
    EXPECT_EQ(d.ewald_cutoff(), 10);
    EXPECT_EQ(d.ewald_accuracy(), 1e-8);
}

TEST(DFTB2, SetPredictorRejectsNegativeOrder)
{
    DFTB2 d{DftbSkSet::MioSketch};
    EXPECT_FALSE(d.predictor_order());
    EXPECT_THROW(d.set_predictor(-1), std::invalid_argument);
    d.set_predictor(2);
    EXPECT_EQ(d.predictor_order(), 2);
}

TEST(DFTB2, ComponentBaseSharesObjectAddress)
{
    // nanobind upcasts DFTB2 to its bound `cpu::Component` base without
    // adjusting the pointer; a nonzero base offset made the Python
    // `set_evaluator(DFTB2(...))` hand MD a misaligned Component (SIGSEGV in
    // Runtime::build_plan).
    DFTB2 dftb2{DftbSkSet::MioSketch};
    EXPECT_EQ(static_cast<const void*>(static_cast<cpu::Component*>(&dftb2)), static_cast<const void*>(&dftb2));
}

// ── run(): admission ───────────────────────────────────────────────────

TEST(DFTB2, RunRejectsOpenShellWithoutSpinConstants)
{
    auto f = qm::make_o2();
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster, /*charge=*/0, /*multiplicity=*/3};
    qm::expect_throw_has<std::invalid_argument>([&] { d.calc_energy(f); },
                                                {"spin constants", "set_spin(basis_data::kDftbSpinConstantsPbeHa)"});
}

TEST(DFTB2, LastElectronCountSurvivesSuccessfulPreparationWithoutEvaluation)
{
    // Preparing the same H2 frame does not replace the converged Gamma density.
    // DFTB+ 26.1, mio-1-1 and 3ob-3-1, 0 K, 0.74 A, dftbp_get_ref_charges: 1 e per H.
    auto frame = qm::make_h2();
    cpu::Context context;
    Plan<cpu::Component> outer;
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(outer);
    runtime.set_frame(frame);
    runtime.build_components();
    for (auto sk : {DftbSkSet::MioSketch, DftbSkSet::ThreeOb})
    {
        SCOPED_TRACE(sk == DftbSkSet::MioSketch ? "mio" : "3ob");
        auto method = qm::one_cycle(DFTB2{sk});
        auto check_density = [&](const char* stage) {
            SCOPED_TRACE(stage);
            ASSERT_EQ(method.last_occupations().size(), 2u);
            EXPECT_EQ(method.last_occupations().front(), 2.);
            EXPECT_NEAR(method.last_electron_count(), 2., 1e-10);
        };
        method.calc_energy(frame);
        check_density("calc_energy");
        method.prepare({context, frame});
        check_density("prepare");

        method.calc_energy(frame);
        method.build_on(runtime);
        check_density("build_on");
        method.destroy_on(runtime);
        if (sk == DftbSkSet::ThreeOb)
        {
            method.calc_energy(frame);
            method.as_neighbor_consumer()->prepare_neighbor_cell(frame);
            check_density("prepare_neighbor_cell");
        }
    }
    runtime.destroy_components();
}

TEST(DFTB2, BuildOnReservesAtomicSpinStorageForResolvedShells)
{
    auto frame = qm::make_water();
    Plan<cpu::Component> outer;
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(outer);
    runtime.set_frame(frame);
    runtime.build_components();
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster, 1, 2};
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa, /*shell_resolved=*/true);
    d.build_on(runtime);
    EXPECT_GE(d.last_mulliken_spin().capacity(), 3u);
    EXPECT_TRUE(d.last_mulliken_spin().empty());
    d.destroy_on(runtime);
    runtime.destroy_components();
}

// ── forces() ───────────────────────────────────────────────────────────

TEST(DFTB2, CalcForcesTracksChangingThermalGammaColumns)
{
    auto frame = qm::make_h2();
    auto method = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 1, 50});
    // Stretching H2 brings the antibonding level inside the Fermi tail.
    for (double r : {0.74, 4.0, 0.74})
    {
        frame.span(kAtom_x)[1] = r;
        method.calc_forces(frame);
        ASSERT_EQ(method.last_occupations().size(), 2u);
        EXPECT_EQ(method.last_occupations()[1] > 0, r == 4.0);
        // Translation invariance requires zero net force for either rank.
        EXPECT_NEAR(frame.span(kAtom_fx)[0], -frame.span(kAtom_fx)[1], 1e-12);
    }
}

TEST(DFTB2, ForcesRejectsNonfiniteCoordinatesBeforeScc)
{
    auto frame = qm::make_h2();
    frame.span(kAtom_x)[0] = std::numeric_limits<double>::quiet_NaN();
    frame.meta.get(kEnergy) = 123.0;
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 123.0);
    EXPECT_FALSE(method.converged());
}

TEST(DFTB2, ForcesPublishesLastEnergyAndEqualOppositeForces)
{
    auto f = qm::make_h2();
    DFTB2 dftb = qm::one_cycle(DFTB2{DftbSkSet::MioSketch});
    dftb.calc_forces(f);
    EXPECT_TRUE(std::isfinite(dftb.last_energy()));
    EXPECT_NEAR(f.meta.get(kEnergy), dftb.last_energy(), 1e-12);
    EXPECT_NE(f.span(kAtom_fx)[0], 0.0);
    EXPECT_NEAR(f.span(kAtom_fx)[1], -f.span(kAtom_fx)[0], 1e-12);
}

TEST(DFTB2, CalcForcesOfAWrappedMoleculeEqualTheWholeOnes)
{
    const auto check = [](DFTB2 any) {
        DFTB2 method = qm::one_cycle(std::move(any));
        atv_test::expect_wrap_changes_nothing(qm::make_h2(), [&](cpu::Frame& f) { method.calc_forces(f); }, 1e-9);
    };
    {
        SCOPED_TRACE("mio, lattice");
        check(DFTB2{DftbSkSet::MioSketch});
    }
    {
        SCOPED_TRACE("mio, cluster");
        check(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    }
    {
        SCOPED_TRACE("3ob, cluster");
        check(DFTB2{DftbSkSet::ThreeOb, DftbBoundary::cluster});
    }
    {
        SCOPED_TRACE("mio, lattice, D3 without a lattice sum");
        DFTB2 method{DftbSkSet::MioSketch};
        method.set_dispersion(DftbD3{});
        check(std::move(method));
    }
}

TEST(DFTB2, CalcEnergyOfAConstFrameMakesAWrappedClusterWhole)
{
    const cpu::Frame whole = atv_test::at_cell_corner(qm::make_h2());
    cpu::Frame moved = whole;
    cpu::md::wrap_owned(moved, moved.nlocal());
    const cpu::Frame& wrapped = moved;
    DFTB2 method = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    method.calc_energy(whole);
    const double energy = method.last_energy();
    method.calc_energy(wrapped);
    EXPECT_NEAR(method.last_energy(), energy, 1e-8);
}

TEST(DFTB2, ConstructorMovesParameters)
{
    DFTB2 original{DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 3};
    original.set_dispersion(DftbD3{.three_body = true});
    original.set_k_points({.mesh = {2, 1, 1}});
    original.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    original.set_convergence(1e-9);
    const DFTB2 moved{std::move(original)};
    ASSERT_TRUE(moved.dispersion());
    EXPECT_TRUE(std::get<DftbD3>(*moved.dispersion()).three_body);
    EXPECT_EQ(moved.k_points().mesh[0], 2);
    EXPECT_EQ(moved.multiplicity(), 3);
    EXPECT_FALSE(moved.spin_w_ha().empty());
    EXPECT_EQ(moved.tol(), 1e-9);
}
