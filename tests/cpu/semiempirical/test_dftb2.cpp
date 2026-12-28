/// @file tests/cpu/semiempirical/test_dftb2.cpp
/// @brief Unit tests of `cpu::semiempirical::DFTB2` (cpu/semiempirical/dftb2.h)
///        on the static mio SK tables (H/C/N/O): construction, setters, the refusals of
///        `calc_energy()` / `calc_forces()` / `td_casida()` (spin constants,
///        shell-resolved spin, basis, coordinates, elements), the published
///        energy and forces, and the object layout the Python binding relies
///        on. Table pins: basis_data/test_dftb_mio_tables.cpp.

#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2.h"
#include "atomiverse/cpu/semiempirical/td_dftb2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/wrapped_molecule.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

namespace
{

cpu::Frame make_o2(double r = 1.21)
{
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = f.span(kAtom_atomic_number)[1] = 8;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = r;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 0.0;
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_mass)[i] = 15.999;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.box = cpu::Box::cubic(30.0);
    f.meta.get(kEnergy) = 0;
    return f;
}

/// @brief `d` limited to one SCC cycle. Two equal atoms have no charge transfer,
///        so the first cycle is already the solution.
DFTB2 one_cycle(DFTB2 d)
{
    d.set_max_iter(1);
    return d;
}

} // namespace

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
    EXPECT_THROW(DFTB2(DftbSkSet::ThreeOb, DftbBoundary::lattice), std::invalid_argument);
    EXPECT_THROW(DFTB2(DftbSkSet::ThreeOb, DftbBoundary::cluster, 1), std::invalid_argument);
    EXPECT_THROW(DFTB2(DftbSkSet::ThreeOb, DftbBoundary::cluster, 0, 3), std::invalid_argument);
}

TEST(DFTB2, ConstructorRejectsMultiplicityBelowOne)
{
    EXPECT_THROW(DFTB2(DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 0), std::invalid_argument);
}

TEST(DFTB2, ConstructorRejectsInvalidElectronicTemperature)
{
    for (double temperature : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(DFTB2(DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 1, temperature), std::invalid_argument);
    EXPECT_THROW(DFTB2(DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3, 300), std::invalid_argument);
    EXPECT_THROW(DFTB2(DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 1, 300), std::invalid_argument);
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
    auto f = make_o2();
    DFTB2 d = one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3});
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    d.calc_energy(f);
    const double pbe = d.last_energy();
    d.set_spin(basis_data::kDftbSpinConstantsLdaHa);
    d.calc_energy(f);
    EXPECT_GT(std::abs(d.last_energy() - pbe), 1e-6);
}

TEST(DFTB2, SetKPointsRejectsEmptyAxisAndClusterMesh)
{
    DFTB2 lattice{DftbSkSet::MioSketch};
    EXPECT_THROW(lattice.set_k_points({.mesh = {1, 0, 1}}), std::invalid_argument);
    EXPECT_EQ(lattice.k_points().mesh, (std::array<int, 3>{1, 1, 1}));
    DFTB2 cluster{DftbSkSet::MioSketch, DftbBoundary::cluster};
    EXPECT_THROW(cluster.set_k_points({.mesh = {1, 2, 1}}), std::invalid_argument);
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

TEST(DFTB2, SetDispersionRejectsInvalidParameters)
{
    DFTB2 d{DftbSkSet::MioSketch};
    EXPECT_THROW(d.set_dispersion(DftbD3{.cutoff = 0}), std::invalid_argument);
    EXPECT_THROW(d.set_dispersion(DftbD3{.s8 = std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
    EXPECT_FALSE(d.dispersion());
    DFTB2 thermal{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 1, 300};
    EXPECT_THROW(thermal.set_dispersion(DftbD3{.periodic = true}), std::invalid_argument);
}

TEST(DFTB2, SetDispersionTakesEffectOnAPreparedMethod)
{
    auto f = qm::make_water();
    cpu::Context ctx;
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster};
    d.build({ctx, f});
    d.launch({ctx, f, 0, 0});
    EXPECT_EQ(d.last_e_disp(), 0);
    d.set_dispersion(DftbD3{.three_body = true});
    d.launch({ctx, f, 0, 0});
    const double three_body = d.last_e_disp();
    EXPECT_NE(three_body, 0);
    d.set_dispersion(DftbD3{});
    d.launch({ctx, f, 0, 0});
    EXPECT_NE(d.last_e_disp(), three_body);
    d.set_dispersion(std::nullopt);
    d.launch({ctx, f, 0, 0});
    EXPECT_EQ(d.last_e_disp(), 0);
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
    DFTB2 d = one_cycle(DFTB2{DftbSkSet::MioSketch});
    EXPECT_TRUE(d.spin_w_ha().empty());
    EXPECT_NO_THROW(d.calc_energy(f));
    EXPECT_TRUE(std::isfinite(d.last_energy()));
}

TEST(DFTB2, RunClosedShellIgnoresShellResolvedSpin)
{
    auto f = qm::make_h2();
    DFTB2 d = one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    d.set_spin({}, /*shell_resolved=*/true);
    EXPECT_NO_THROW(d.calc_energy(f));
}

TEST(DFTB2, RunRejectsOpenShellWithoutSpinConstants)
{
    auto f = make_o2();
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster, /*charge=*/0, /*multiplicity=*/3};
    qm::expect_throw_has<std::invalid_argument>([&] { d.calc_energy(f); },
                                                {"spin constants", "set_spin(basis_data::kDftbSpinConstantsPbeHa)"});
}

// O2 has equal atomic spins already at the first iteration. Its opposite
// s and p residuals must still prevent convergence.
TEST(DFTB2, RunRejectsUnconvergedShellRedistribution)
{
    auto f = make_o2();
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3};
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa, /*shell_resolved=*/true);
    d.set_max_iter(1);
    qm::expect_throw_has<std::runtime_error>([&] { d.calc_energy(f); }, {"SCC did not converge"});
}

TEST(DFTB2, RunAcceptsOpenShellWithSpinConstants)
{
    auto f = make_o2();
    DFTB2 d = one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster, /*charge=*/0, /*multiplicity=*/3});
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    EXPECT_FALSE(d.shell_resolved_spin());
    EXPECT_NO_THROW(d.calc_energy(f));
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

TEST(DFTB2, ForcesRejectsUnsupportedElement)
{
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 26; // Fe
    f.box = cpu::Box::cubic(10.0);
    f.meta.get(kEnergy) = 0;
    DFTB2 dftb{DftbSkSet::MioSketch};
    EXPECT_THROW(dftb.calc_forces(f), std::runtime_error);
}

TEST(DFTB2, ForcesPublishesLastEnergyAndEqualOppositeForces)
{
    auto f = qm::make_h2();
    DFTB2 dftb = one_cycle(DFTB2{DftbSkSet::MioSketch});
    dftb.calc_forces(f);
    EXPECT_TRUE(std::isfinite(dftb.last_energy()));
    EXPECT_NEAR(f.meta.get(kEnergy), dftb.last_energy(), 1e-12);
    EXPECT_NE(f.span(kAtom_fx)[0], 0.0);
    EXPECT_NEAR(f.span(kAtom_fx)[1], -f.span(kAtom_fx)[0], 1e-12);
}

TEST(DFTB2, ForcesMatchesDftbPlusH2Energy)
{
    // Offline pin: DFTB+ 24.1 + mio-1-1 H2 @ 0.74 Å → -18.36635052 eV.
    // Unit tol is looser than the regression (1e-3).
    auto f = qm::make_h2(0.74);
    DFTB2 dftb = one_cycle(DFTB2{DftbSkSet::MioSketch});
    dftb.set_convergence(1e-8);
    dftb.calc_forces(f);
    constexpr double kPin = -18.36635052;
    EXPECT_NEAR(dftb.last_energy(), kPin, 5e-3);
}

TEST(DFTB2, ForcesUsesOnlyCentralPairsForClusters)
{
    for (int multiplicity : {1, 3})
    {
        auto large = qm::make_h2(0.74);
        auto small = qm::make_h2(0.74);
        small.box = cpu::Box::cubic(1.48);
        DFTB2 d = one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, multiplicity});
        d.set_spin(basis_data::kDftbSpinConstantsPbeHa);
        d.calc_forces(large);
        const double rep = d.last_e_rep();
        const double energy = d.last_energy();
        d.calc_forces(small);
        EXPECT_DOUBLE_EQ(d.last_e_rep(), rep);
        EXPECT_NEAR(d.last_energy(), energy, 1e-10);
        EXPECT_NEAR(small.span(kAtom_fx)[0], large.span(kAtom_fx)[0], 1e-10);
    }
}

TEST(DFTB2, RunIncludesRepulsiveImagesForLattices)
{
    auto f = qm::make_h2(0.74);
    f.box = cpu::Box::cubic(1.48);
    DFTB2 cluster = one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    cluster.calc_energy(f);
    const double isolated = cluster.last_e_rep();
    DFTB2 lattice = one_cycle(DFTB2{DftbSkSet::MioSketch});
    lattice.calc_energy(f);
    // Only the central bond and its equal-length image lie within 2.08 bohr.
    ASSERT_GT(std::abs(isolated), 1e-6);
    EXPECT_NEAR(lattice.last_e_rep(), 2 * isolated, 1e-12);
}

TEST(DFTB2, CalcForcesOfAWrappedMoleculeEqualTheWholeOnes)
{
    const auto water = qm::make_stretched_water();
    const auto check = [&](DFTB2 method) {
        method.set_convergence(1e-11);
        atv_test::expect_wrap_changes_nothing(water, [&](cpu::Frame& f) { method.calc_forces(f); }, 1e-8);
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
    const cpu::Frame whole = atv_test::at_cell_corner(qm::make_stretched_water());
    cpu::Frame moved = whole;
    cpu::md::wrap_owned(moved, moved.nlocal());
    const cpu::Frame& wrapped = moved;
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_convergence(1e-11);
    method.calc_energy(whole);
    const double energy = method.last_energy();
    method.calc_energy(wrapped);
    EXPECT_NEAR(method.last_energy(), energy, 1e-8);
}

// ── td_casida(): admission ─────────────────────────────────────────────

TEST(DFTB2, TdCasidaUsesRestrictedFullResponse)
{
    auto f = qm::make_h2();
    DFTB2 d = one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    const auto t = d.td_casida(f, 1, TdDftbChannel::triplet);
    ASSERT_EQ(t.n_pair, 1);
    const double gap = t.ks_gap_ev.at(0);
    const double q = t.transition_charge.at(0);
    EXPECT_NEAR(t.transition_charge.at(1), -q, 1e-10);
    EXPECT_GT(std::abs(q), 0.5);
    // Two equal on-site contributions, W_ss(H) = -0.072 Ha.
    const double k = -0.072 * units::kHartreeInEv * 2 * q * q;
    EXPECT_NEAR(t.casida_ev2.at(0), gap * (gap + 4 * k), 1e-12);
}

TEST(DFTB2, TdCasidaNormalizesLengthDipoleAndStrength)
{
    auto f = qm::make_h2(0.74);
    DFTB2 d = one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    const auto s = d.td_casida(f, 1);
    const double dipole =
        0.74 * std::abs(s.transition_charge.at(0)) * std::sqrt(2 * s.ks_gap_ev.at(0) / s.energy_ev.at(0));
    const auto& mu = s.transition_dipole;
    EXPECT_NEAR(std::hypot(mu.at(0), mu.at(1), mu.at(2)), dipole, 1e-12);
    const double au = dipole * units::kAngstromInBohr;
    EXPECT_NEAR(s.oscillator_strength.at(0), (2.0 / 3.0) * s.energy_ev.at(0) * units::kEvInHartree * au * au, 1e-12);
}

TEST(DFTB2, TdCasidaOfAWrappedMoleculeEqualsTheWholeOne)
{
    const cpu::Frame whole = atv_test::at_cell_corner(qm::make_stretched_water());
    cpu::Frame wrapped = whole;
    cpu::md::wrap_owned(wrapped, wrapped.nlocal());
    for (const auto boundary : {DftbBoundary::cluster, DftbBoundary::lattice})
    {
        DFTB2 d{DftbSkSet::MioSketch, boundary};
        d.set_convergence(1e-11);
        const auto expected = d.td_casida(whole, 2);
        const auto got = d.td_casida(wrapped, 2);
        for (int s = 0; s < 2; ++s)
        {
            EXPECT_NEAR(got.energy_ev.at(s), expected.energy_ev.at(s), 1e-8);
            EXPECT_NEAR(got.oscillator_strength.at(s), expected.oscillator_strength.at(s), 1e-8);
        }
    }
}

TEST(CasidaRoots, ConstructorSelectsLowestEigenpairsByChannel)
{
    using cpu::semiempirical::internal::CasidaRoots;
    TdDftbResult response;
    response.n_pair = 3;
    // The coupled block has eigenvalues 1 and 9. The isolated mode lies between them.
    const std::vector<double> matrix{5, 0, 4, 0, 4, 0, 4, 0, 5};
    response.casida_ev2 = matrix;
    for (auto channel : {TdDftbChannel::singlet, TdDftbChannel::triplet})
    {
        response.channel = channel;
        const CasidaRoots first(response, 1);
        ASSERT_EQ(first.lambda.size(), 1u);
        EXPECT_NEAR(first.lambda.front(), 1, 1e-11);
        EXPECT_EQ(first.vectors.size(), channel == TdDftbChannel::singlet ? 3u : 0u);
        const CasidaRoots low(response, 2);
        EXPECT_EQ(response.casida_ev2, matrix);
        ASSERT_EQ(low.lambda.size(), 2u);
        EXPECT_NEAR(low.lambda[0], 1, 1e-11);
        EXPECT_NEAR(low.lambda[1], 4, 1e-11);
        if (channel == TdDftbChannel::triplet)
        {
            EXPECT_TRUE(low.vectors.empty());
            continue;
        }
        ASSERT_EQ(low.vectors.size(), 6u);
        // Eigenvector signs are arbitrary.
        const auto& v = low.vectors;
        EXPECT_NEAR(std::abs(v[0]), std::sqrt(0.5), 1e-11);
        EXPECT_NEAR(v[1], 0, 1e-11);
        EXPECT_NEAR(v[2], -v[0], 1e-11);
        EXPECT_NEAR(v[3], 0, 1e-11);
        EXPECT_NEAR(std::abs(v[4]), 1, 1e-11);
        EXPECT_NEAR(v[5], 0, 1e-11);
    }
}

TEST(DFTB2, TdCasidaRejectsTripletWithoutSpinConstants)
{
    auto f = qm::make_h2();
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster};
    qm::expect_throw_has<std::invalid_argument>([&] { d.td_casida(f, 1, TdDftbChannel::triplet); },
                                                {"spin constants", "set_spin(basis_data::kDftbSpinConstantsPbeHa)"});
}

TEST(DFTB2, TdCasidaRejectsShellResolvedSpin)
{
    auto f = qm::make_h2();
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster};
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa, /*shell_resolved=*/true);
    qm::expect_throw_has<std::runtime_error>([&] { d.td_casida(f, 1, TdDftbChannel::triplet); }, {"shell-resolved"});
}

TEST(DFTB2, StressGammaReturnsTensorShear)
{
    // With no image interactions the bond virial is proportional to r ⊗ r.
    auto f = qm::make_h2(0.6);
    f.span(kAtom_y)[1] = -0.6;
    f.span(kAtom_z)[1] = 0.6;
    for (auto sk : {DftbSkSet::MioSketch, DftbSkSet::ThreeOb})
    {
        for (auto boundary : {DftbBoundary::cluster, DftbBoundary::lattice})
        {
            if (sk == DftbSkSet::ThreeOb && boundary == DftbBoundary::lattice)
                continue;
            DFTB2 d = one_cycle(DFTB2{sk, boundary});
            for (bool dispersion : {false, true})
            {
                d.set_dispersion(dispersion ? std::optional(DftbD3{}) : std::nullopt);
                const auto s = d.calc_stress(f);
                ASSERT_GT(std::abs(s[0]), 1e-6);
                EXPECT_NEAR(s[1], s[0], 1e-12);
                EXPECT_NEAR(s[2], s[0], 1e-12);
                EXPECT_NEAR(s[3], -s[0], 1e-12);
                EXPECT_NEAR(s[4], s[0], 1e-12);
                EXPECT_NEAR(s[5], -s[0], 1e-12);
            }
        }
    }
}

TEST(DFTB2, StressMultiKReturnsTensorShear)
{
    // No hopping to other cells. The bond virial is proportional to r ⊗ r.
    auto f = qm::make_h2(0.6);
    f.span(kAtom_y)[1] = -0.6;
    f.span(kAtom_z)[1] = 0.6;
    DFTB2 d = one_cycle(DFTB2{DftbSkSet::MioSketch});
    d.set_k_points({.mesh = {3, 1, 1}});
    for (bool dispersion : {false, true})
    {
        d.set_dispersion(dispersion ? std::optional(DftbD3{}) : std::nullopt);
        const auto s = d.calc_stress(f);
        ASSERT_GT(std::abs(s[0]), 1e-6);
        EXPECT_NEAR(s[3], -s[0], 1e-12);
        EXPECT_NEAR(s[4], s[0], 1e-12);
        EXPECT_NEAR(s[5], -s[0], 1e-12);
    }
}

TEST(DFTB2, StressOpenShellMultiKMatchesStrainDerivative)
{
    // Each atom overlaps with its own images. The spin potential acts on
    // those bonds too.
    const std::array<double, 3> cell{3.2, 3.0, 3.4};
    const auto strained = [&](double xx, double yy) {
        auto f = make_o2(1.21 * (1 + xx));
        f.box = cpu::Box::orthorhombic(cell[0] * (1 + xx), cell[1] * (1 + yy), cell[2]);
        return f;
    };
    const auto method = [] {
        DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 3};
        d.set_spin(basis_data::kDftbSpinConstantsPbeHa);
        d.set_k_points({.mesh = {2, 1, 1}});
        d.set_convergence(1e-11);
        d.set_max_iter(500);
        return d;
    };
    const auto energy = [&](double xx, double yy) {
        auto f = strained(xx, yy);
        DFTB2 d = method();
        d.calc_energy(f);
        return d.last_energy();
    };
    auto f = strained(0, 0);
    const auto stress = method().calc_stress(f);
    constexpr double h = 1e-4;
    const double volume = cell[0] * cell[1] * cell[2];
    EXPECT_NEAR(stress[0], (energy(-h, 0) - energy(h, 0)) / (2 * h * volume), 1e-6);
    EXPECT_NEAR(stress[1], (energy(0, -h) - energy(0, h)) / (2 * h * volume), 1e-6);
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
    EXPECT_TRUE(moved.dispersion()->three_body);
    EXPECT_EQ(moved.k_points().mesh[0], 2);
    EXPECT_EQ(moved.multiplicity(), 3);
    EXPECT_FALSE(moved.spin_w_ha().empty());
    EXPECT_EQ(moved.tol(), 1e-9);
}
