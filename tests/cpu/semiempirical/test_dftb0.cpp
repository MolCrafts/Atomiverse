/// @file tests/cpu/semiempirical/test_dftb0.cpp
/// @brief Unit tests of `cpu::semiempirical::DFTB0` (cpu/semiempirical/dftb0.h):
///        parameter sets, molecular results, input rejection and the layout the Python binding
///        relies on.

#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"
#ifdef ATV_HAS_EVALUATE
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/units/frame.h"
#endif
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"
#include "support/wrapped_molecule.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

TEST(DFTB0, ComponentBaseSharesObjectAddress)
{
    // nanobind upcasts DFTB0 to its bound `cpu::Component` base without
    // adjusting the pointer; a nonzero base offset hands MD a misaligned
    // Component (SIGSEGV in Runtime::build_plan).
    DFTB0 dftb0;
    EXPECT_EQ(static_cast<const void*>(static_cast<cpu::Component*>(&dftb0)), static_cast<const void*>(&dftb0));
}

TEST(DFTB0, SetKPointsRejectsInvalidOffsetsOnLattice)
{
    DFTB0 method(DftbBoundary::lattice);
    const electronic::MonkhorstPack shifted{.offsets = std::array{1, 0, 0}};
    method.set_k_points(shifted);
    EXPECT_THROW(method.set_k_points({.offsets = std::array{0, 2, 0}}), std::invalid_argument);
    EXPECT_EQ(method.k_points(), shifted);
}

TEST(DFTB0, RunRejectsUnsupportedSpeciesAndOddValence)
{
    DFTB0 method;
    auto frame = atv_test::semiempirical::make_fluorine_atom();
    EXPECT_THROW(method.calc_energy(frame), std::runtime_error);
    frame.span(kAtom_atomic_number)[0] = 7;
    EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_TRUE(std::isnan(method.last_energy()));
}

TEST(DFTB0, LaunchRequiresRebuildWhenOccupationChanges)
{
    auto frame = atv_test::semiempirical::make_water();
    cpu::FramePairs pairs(frame, 6., cpu::NeighborListMode::Full);
    auto ctx = pairs.context();
    for (int i = 0; i < frame.nlocal(); ++i)
        ctx.frame.span(kAtom_atomic_number)[i] = frame.span(kAtom_atomic_number)[i];
    DFTB0 method(DftbBoundary::lattice);
    method.build({ctx.runtime, ctx.frame});
    DFTB0 hot(DftbBoundary::lattice, DftbSkSet::MioSketch, 0, 6000.);
    ctx.frame.span(kAtom_atomic_number)[0] = 6;
    hot.build({ctx.runtime, ctx.frame});
    // C -> N preserves the orbitals and the number of complete pairs.
    ctx.frame.span(kAtom_atomic_number)[0] = 7;
    EXPECT_THROW(hot.launch(ctx), std::invalid_argument);
    // O -> C preserves the six orbitals but changes the occupied count from four to three.
    ctx.frame.span(kAtom_atomic_number)[0] = 6;
    EXPECT_THROW(method.launch(ctx), std::invalid_argument);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_TRUE(std::isnan(method.last_energy()));
}

TEST(DFTB0, ForcesRejectsCoincidentSitesWithoutPublishing)
{
    DFTB0 method;
    auto frame = atv_test::semiempirical::make_h2(0.0);
    frame.meta.get(kEnergy) = 42;
    frame.span(kAtom_charge)[0] = 3;
    frame.span(kAtom_fx)[1] = 7;
    EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
    EXPECT_EQ(frame.meta.get(kEnergy), 42);
    EXPECT_EQ(frame.span(kAtom_charge)[0], 3);
    EXPECT_EQ(frame.span(kAtom_fx)[1], 7);
}

TEST(DFTB0, RunPublishesNeutralChargesAndPreservesForces)
{
    DFTB0 method;
    auto frame = atv_test::semiempirical::make_h2();
    frame.span(kAtom_charge)[0] = 1;
    frame.span(kAtom_charge)[1] = -1;
    frame.span(kAtom_fx)[0] = 7;
    method.calc_energy(frame);
    EXPECT_TRUE(std::isfinite(method.last_energy()));
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), method.last_energy());
    ASSERT_EQ(method.last_charges().size(), 2u);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(method.last_charges()[i], 0, 1e-12);
        EXPECT_EQ(frame.span(kAtom_charge)[i], method.last_charges()[i]);
    }
    EXPECT_EQ(frame.span(kAtom_fx)[0], 7);
}

TEST(DFTB0, ForcesFactorizeForSeparatedDimers)
{
    // A block diagonal problem exercises the threaded contractions with
    // degenerate occupied levels and no inter-dimer matrix elements.
    auto pair = atv_test::semiempirical::make_h2();
    DFTB0 method;
    method.calc_forces(pair);
    constexpr int count = 32;
    cpu::Frame frame(2 * count);
    frame.box = cpu::Box::cubic(20.0 * count);
    for (int i = 0; i < 2 * count; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = pair.span(kAtom_x)[i % 2];
        const int molecule = i / 2;
        frame.span(kAtom_y)[i] = 20.0 * molecule;
        frame.span(kAtom_z)[i] = 0;
    }
    method.calc_forces(frame);
    for (int i = 0; i < 2 * count; ++i)
    {
        EXPECT_NEAR(frame.span(kAtom_fx)[i], pair.span(kAtom_fx)[i % 2], 1e-10);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], 0, 1e-10);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], 0, 1e-10);
        EXPECT_NEAR(frame.span(kAtom_charge)[i], 0, 1e-10);
    }
}

TEST(DFTB0, CalcForcesOfAWrappedMoleculeEqualTheWholeOnes)
{
    DFTB0 method;
    atv_test::expect_wrap_changes_nothing(
        atv_test::semiempirical::make_stretched_water(), [&](cpu::Frame& f) { method.calc_forces(f); }, 1e-8);
}

TEST(DFTB0, ConstructorRejectsInvalidTablesAndThreeObLattice)
{
    EXPECT_EQ(DFTB0().sk_set(), DftbSkSet::MioSketch);
    EXPECT_THROW(DFTB0(DftbBoundary::cluster, static_cast<DftbSkSet>(99)), std::invalid_argument);
    EXPECT_THROW(DFTB0(DftbBoundary::lattice, DftbSkSet::ThreeOb), std::invalid_argument);
    EXPECT_THROW(DFTB0(DftbBoundary::lattice, DftbSkSet::ThreeOb, 0, 300.), std::invalid_argument);
    EXPECT_THROW(DFTB0(DftbBoundary::lattice, DftbSkSet::MioSketch, 1, 300.), std::invalid_argument);
}

TEST(DFTB0, CalcForcesThreeObUsesOnlyTheNearestImage)
{
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::ThreeOb);
    auto frame = atv_test::semiempirical::make_stretched_water();
    frame.box = cpu::Box::cubic(5.);
    atv_test::expect_wrap_changes_nothing(frame, [&](cpu::Frame& f) { method.calc_forces(f); }, 1e-8);

    auto isolated = frame;
    isolated.box = cpu::Box::cubic(30.);
    method.calc_forces(frame);
    method.calc_forces(isolated);
    EXPECT_NEAR(frame.meta.get(kEnergy), isolated.meta.get(kEnergy), 1e-8);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < frame.nlocal(); ++i)
            EXPECT_NEAR(frame.span(key)[i], isolated.span(key)[i], 1e-8);
    }
}

TEST(DFTB0, EvaluateRefreshesPrivateThreeObNeighbors)
{
    auto parent = atv_test::semiempirical::make_water();
    cpu::FramePairs pairs(parent, 2., cpu::NeighborListMode::Half);
    auto qm = atv_test::semiempirical::make_h2(9.);
    auto& runtime = pairs.context().runtime;
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::ThreeOb);
    method.prepare({runtime, qm});

    // Move the second hydrogen from outside the cutoff to an image across the face.
    qm.span(kAtom_x)[1] = 20. - 0.74;
    method.evaluate({runtime, qm});
    auto isolated = atv_test::semiempirical::make_h2(0.74);
    method.calc_forces(isolated);
    EXPECT_NEAR(qm.meta.get(kEnergy), isolated.meta.get(kEnergy), 1e-8);
    for (int i = 0; i < qm.nlocal(); ++i)
        EXPECT_NEAR(qm.span(kAtom_fx)[i], -isolated.span(kAtom_fx)[i], 1e-8);
}

TEST(DFTB0, LaunchRejectsInsufficientThreeObCutoff)
{
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::ThreeOb);
    ASSERT_EQ(method.as_neighbor_consumer(), &method);
    ASSERT_GT(method.neighbor_cutoff(), 1.);
    auto frame = atv_test::semiempirical::make_water();
    cpu::FramePairs pairs(frame, 1., cpu::NeighborListMode::Full);
    auto ctx = pairs.context();
    for (int i = 0; i < frame.nlocal(); ++i)
        ctx.frame.span(kAtom_atomic_number)[i] = frame.span(kAtom_atomic_number)[i];
    method.build({ctx.runtime, ctx.frame});
    EXPECT_THROW(method.launch(ctx), std::runtime_error);
}

namespace
{
// Formamide, then a distorted second molecule in the stacked dimer (Å).
constexpr std::array<int, 6> elements{6, 8, 7, 1, 1, 1};
constexpr std::array<std::array<double, 3>, 12> positions{{
    {0., 0., 0.},
    {1.21, 0.04, -0.03},
    {-0.68, 1.17, 0.10},
    {-0.55, -0.93, 0.04},
    {-0.21, 2.02, 0.36},
    {-1.67, 1.13, -0.11},
    {0.45, 0.21, 3.26},
    {-0.713, 0.149, 3.313},
    {1.13, -0.96, 3.36},
    {1., 1.14, 3.30},
    {0.632, -1.774, 3.568},
    {2.12, -0.92, 3.15},
}};

cpu::Frame formamide(int count, bool reverse = false)
{
    cpu::Frame frame(count);
    frame.box = cpu::Box::cubic(40.);
    for (int i = 0; i < count; ++i)
    {
        const int row = reverse ? count - 1 - i : i;
        frame.span(kAtom_atomic_number)[i] = elements[row % 6];
        frame.span(kAtom_tag)[i] = row + 1;
        frame.span(kAtom_x)[i] = positions[row][0];
        frame.span(kAtom_y)[i] = positions[row][1];
        frame.span(kAtom_z)[i] = positions[row][2];
    }
    return frame;
}

// DFTB+ 26.1 library, coordinates above (1.8897261245650618 Bohr/Å).
// SCC=No, neutral, H:s C/O/N:p, RelativelyRobust, Fermi 0 K, FiniteDiff
// delta=2^-13 Bohr, no dispersion or field. get_energy (27.211386245988 eV/Ha).
// Rows of get_gross_charges (e) and -get_gradients (eV/Å) in order:
// 3ob-3-1 monomer, 3ob-3-1 dimer, mio-1-1 monomer.
constexpr double three_ob_energy = -233.74859746690154;
using FormamideRows = std::array<std::array<double, 4>, 24>;

void check_formamide(const cpu::Frame& frame, int offset)
{
    const auto rows = atv_test::Reference::load<FormamideRows>("dftb0_formamide");
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        SCOPED_TRACE(i);
        // The neighbor list can reorder the driver's rows. Tags follow the input geometry.
        const auto tag = frame.span(kAtom_tag)[i];
        ASSERT_GE(tag, 1);
        ASSERT_LE(tag, frame.nlocal());
        const auto& ref = rows[offset + tag - 1];
        EXPECT_NEAR(frame.span(kAtom_charge)[i], ref[0], 1e-5);
        EXPECT_NEAR(frame.span(kAtom_fx)[i], ref[1], 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], ref[2], 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], ref[3], 1e-4);
    }
}
} // namespace

TEST(DFTB0, CalcForcesMatchesFormamideInEitherOrder)
{
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::ThreeOb);
    for (const bool reverse : {false, true})
    {
        auto monomer = formamide(6, reverse);
        method.calc_forces(monomer);
        EXPECT_NEAR(method.last_energy(), three_ob_energy, 1e-5);
        check_formamide(monomer, 0);
        auto dimer = formamide(12, reverse);
        method.calc_forces(dimer);
        EXPECT_NEAR(method.last_energy(), -467.0512425109384, 1e-5);
        check_formamide(dimer, 6);
    }
}

TEST(DFTB0, CalcForcesUsesMioByDefault)
{
    DFTB0 implicit;
    DFTB0 explicit_mio(DftbBoundary::cluster, DftbSkSet::MioSketch);
    for (auto* method : {&implicit, &explicit_mio})
    {
        auto frame = formamide(6);
        method->calc_forces(frame);
        EXPECT_NEAR(method->last_energy(), -233.30185588590453, 1e-5);
        check_formamide(frame, 18);
    }
}

TEST(DFTB0, CalcEnergyPublishesThreeObFormamideSpectrumAndCharges)
{
    auto frame = formamide(6);
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::ThreeOb);
    method.calc_energy(frame);
    EXPECT_NEAR(frame.meta.get(kEnergy), three_ob_energy, 1e-5);
    const auto rows = atv_test::Reference::load<FormamideRows>("dftb0_formamide");
    for (int i = 0; i < frame.nlocal(); ++i)
        EXPECT_NEAR(frame.span(kAtom_charge)[i], rows[i][0], 1e-5);
    // DFTB+ 26.1 band.out, 3ob-3-1 monomer, bands 9 and 10 printed to four decimals in eV.
    const auto bands = method.last_eigenvalues();
    ASSERT_EQ(bands.size(), 1u);
    ASSERT_EQ(bands.front().size(), 15u);
    EXPECT_NEAR(bands.front()[8], -7.3745, 5e-5);
    EXPECT_NEAR(bands.front()[9], -0.7237, 5e-5);
}

#ifdef ATV_HAS_EVALUATE
TEST(DFTB0, LaunchUsesParentLengthForThreeObNeighbors)
{
    auto frame = formamide(6);
    units::annotate(frame, "electronic");
    for (const auto& [style, reach] : {std::pair{"electron", 14.0}, std::pair{"nano", 0.75}})
    {
        auto parent = units::convert(frame, style);
        cpu::Evaluate driver;
        driver.set_units(style);
        driver.set_neighbor(cpu::NeighborList<>{reach, 0.3});
        driver.set_evaluator(DFTB0{DftbBoundary::cluster, DftbSkSet::ThreeOb});
        driver.build();
        driver.run(parent);
        const auto result = units::convert(parent, "electronic");
        EXPECT_NEAR(result.meta.get(kEnergy), three_ob_energy, 1e-5);
        check_formamide(result, 0);
    }
}
#endif

TEST(DFTB0, CalcEnergyRejectsImpossibleElectronCounts)
{
    auto frame = atv_test::semiempirical::make_h2();
    EXPECT_EQ(DFTB0().charge(), 0);
    EXPECT_THROW(DFTB0(DftbBoundary::lattice, DftbSkSet::MioSketch, 2), std::invalid_argument);
    for (auto sk : {DftbSkSet::MioSketch, DftbSkSet::ThreeOb})
    {
        for (int charge : {1, 2, 4, -4, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()})
        {
            SCOPED_TRACE(charge);
            DFTB0 method(DftbBoundary::cluster, sk, charge);
            EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
            EXPECT_TRUE(method.last_charges().empty());
            EXPECT_TRUE(std::isnan(method.last_energy()));
        }
    }
}

TEST(DFTB0, CalcForcesFillsTheLastOrbitalAndRechecksSpecies)
{
    auto frame = atv_test::semiempirical::make_fluorine_atom();
    frame.span(kAtom_atomic_number)[0] = 1;
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::MioSketch, -1);
    method.calc_forces(frame);
    EXPECT_NEAR(frame.span(kAtom_charge)[0], -1., 1e-12);
    frame.span(kAtom_atomic_number)[0] = 8;
    EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_TRUE(std::isnan(method.last_energy()));
}

TEST(DFTB0, LaunchRequiresFullNeighborsForIons)
{
    auto frame = atv_test::semiempirical::make_water();
    cpu::FramePairs pairs(frame, 8., cpu::NeighborListMode::Half);
    auto ctx = pairs.context();
    for (int i = 0; i < frame.nlocal(); ++i)
        ctx.frame.span(kAtom_atomic_number)[i] = frame.span(kAtom_atomic_number)[i];
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::MioSketch, 2);
    ASSERT_EQ(method.as_neighbor_consumer(), &method);
    method.build({ctx.runtime, ctx.frame});
    EXPECT_THROW(method.launch(ctx), std::runtime_error);
}

namespace
{
// DFTB+ 26.1 library, mio-1-1, SCC=No, Fermi 0 K, H:s C/N/O:p, PrintForces=Yes.
// Charge and coordinates (Å) below. get_energy in eV, then get_gross_charges
// in e and minus get_gradients in eV/Å. 1.8897261245650618 Bohr/Å and 27.211386245988 eV/Ha.
struct IonSite
{
    int z;
    std::array<double, 3> position;
    double charge;
    std::array<double, 3> force;
};

template <std::size_t N>
void check_ion(const std::array<IonSite, N>& sites, int charge, double energy, double energy_3ob)
{
    cpu::Frame frame(N);
    frame.box = cpu::Box::cubic(30.);
    for (std::size_t i = 0; i < N; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = sites[i].z;
        frame.span(kAtom_x)[i] = sites[i].position[0];
        frame.span(kAtom_y)[i] = sites[i].position[1];
        frame.span(kAtom_z)[i] = sites[i].position[2];
    }
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::MioSketch, charge);
    method.calc_forces(frame);
    EXPECT_NEAR(frame.meta.get(kEnergy), energy, 1e-5);
    const auto q = method.last_charges();
    ASSERT_EQ(q.size(), N);
    EXPECT_NEAR(std::accumulate(q.begin(), q.end(), 0.), charge, 1e-5);
    for (std::size_t i = 0; i < N; ++i)
    {
        SCOPED_TRACE(i);
        EXPECT_NEAR(frame.span(kAtom_charge)[i], sites[i].charge, 1e-5);
        EXPECT_NEAR(frame.span(kAtom_fx)[i], sites[i].force[0], 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], sites[i].force[1], 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], sites[i].force[2], 1e-4);
    }
    // DFTB+ 26.1 get_energy on the same ion with 3ob-3-1 instead of mio-1-1.
    DFTB0 threeob(DftbBoundary::cluster, DftbSkSet::ThreeOb, charge);
    threeob.calc_energy(frame);
    EXPECT_NEAR(frame.meta.get(kEnergy), energy_3ob, 1e-5);
}
} // namespace

TEST(DFTB0, CalcForcesRemovesOneElectronForAmmonium)
{
    constexpr std::array<IonSite, 5> ammonium{{
        {7, {0., 0., 0.}, .176302418016, {-.87178950830, -.66748849207, 1.40809744250}},
        {1, {.62, .60, .56}, .207671207756, {-.37041168402, -.18354124488, -.24751765850}},
        {1, {-.59, -.61, .63}, .204891025407, {.96812270144, .91068361810, -.86581061314}},
        {1, {-.62, .54, -.59}, .205844044908, {-.19204162682, .42986791935, -.03095195299}},
        {1, {.55, -.58, -.61}, .205291303914, {.46612011771, -.48952180050, -.26381721788}},
    }};
    check_ion(ammonium, 1, -101.82271416173381, -102.67512372633823);
}

TEST(DFTB0, CalcForcesAddsOneElectronForAcetate)
{
    constexpr std::array<IonSite, 7> acetate{{
        {6, {0., 0., 0.}, -.302776127809, {1.43413977391, -.97116696101, .45752457608}},
        {6, {1.52, .02, .01}, .886852778372, {-4.53107169162, -1.08046629687, .12970523834}},
        {8, {2.16, 1.08, -.04}, -.900327880938, {2.07839373161, 3.64618728526, -.19311253912}},
        {8, {2.13, -1.10, .07}, -.989070577883, {1.66493722140, -2.86814234443, .13244457135}},
        {1, {-.36, .98, .14}, .095561064304, {-.63464905874, 1.38653264619, .04148742933}},
        {1, {-.39, -.62, .83}, .099166580380, {.19539114476, .03555212800, -.42702985665}},
        {1, {-.33, -.39, -.96}, .110594163574, {-.20714112131, -.14849645715, -.14101941934}},
    }};
    check_ion(acetate, -1, -311.9424875391698, -311.27192996632283);
}

TEST(DFTB0, CalcEnergyConservesElectronsAtDegeneracy)
{
    // Separated H atoms have identical, uncoupled 1s levels. Fermi-Dirac
    // filling gives one electron per orbital and ln(2) per spin state.
    auto frame = atv_test::semiempirical::make_h2(9.);
    for (auto tables : {DftbSkSet::MioSketch, DftbSkSet::ThreeOb})
    {
        DFTB0 method(DftbBoundary::cluster, tables, 0, 300.);
        method.calc_energy(frame);
        const auto occ = method.last_occupations();
        ASSERT_EQ(occ.size(), 2u);
        EXPECT_NEAR(occ[0], 1., 1e-12);
        EXPECT_NEAR(occ[1], 1., 1e-12);
        EXPECT_NEAR(method.last_entropy(), 4. * std::log(2.), 1e-12);
        EXPECT_NEAR(method.last_electron_count(), 2., 1e-12);
        EXPECT_NEAR(method.last_internal_energy() - method.last_energy(),
                    300. * (1.380649e-23 / 1.602176634e-19) * method.last_entropy(), 1e-12);
    }
}

TEST(DFTB0, CalcEnergyDefaultsToIntegerFilling)
{
    auto frame = atv_test::semiempirical::make_h2();
    DFTB0 method;
    method.calc_energy(frame);
    const auto occ = method.last_occupations();
    ASSERT_EQ(occ.size(), 2u);
    EXPECT_EQ(occ[0], 2.);
    EXPECT_EQ(occ[1], 0.);
    EXPECT_EQ(method.last_entropy(), 0.);
    EXPECT_EQ(method.last_energy(), method.last_internal_energy());
}

TEST(DFTB0, LaunchRequiresFullNeighborsForThermalMio)
{
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::MioSketch, 0, 3000.);
    ASSERT_EQ(method.as_neighbor_consumer(), &method);
    auto frame = atv_test::semiempirical::make_h2();
    cpu::FramePairs pairs(frame, method.neighbor_cutoff(), cpu::NeighborListMode::Half);
    auto& runtime = pairs.context().runtime;
    method.build({runtime, frame});
    EXPECT_THROW(method.launch({runtime, frame}), std::runtime_error);
}

TEST(DFTB0, CalcForcesMatchesThermalHydrogenRing)
{
    // DFTB+ 26.1, distorted H4 (mio gap 0.453 eV), SCC=No, neutral, H:s.
    // Input in bohr, Fermi width k_B T in Ha, PrintForces=Yes. No SCC tolerance.
    // detailed.out Total energy (10 decimals in Ha), results.tag mermin_energy,
    // filling, gross_atomic_charges and forces (Ha/bohr). The absolute limits
    // include the different finite differences of the radial interpolants.
    constexpr double hartree = 27.211386245988;
    constexpr double force_unit = hartree * 1.8897261245650618;
    constexpr std::array<std::array<double, 3>, 4> xyz{
        {{0., 0., 0.}, {1.02, .03, 0.}, {1., 1.08, .05}, {-.02, 1.06, -.03}}};
    cpu::Frame frame(4);
    frame.box = cpu::Box::cubic(30.);
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    struct Reference
    {
        DftbSkSet tables;
        double temperature, internal, free;
        std::array<double, 4> occupations, charges;
        std::array<std::array<double, 3>, 4> forces;
    };
    constexpr Reference cases[] = {
        {DftbSkSet::MioSketch,
         1500.,
         -1.0836423232,
         -1.09159590941480,
         {2., 1.70472324338795, .295276756612055, 3.53430872952220e-37},
         {-.033429480992, .033496115123, -.025484673091, .025418038960},
         {{{.049791391062, -.126526199694, -.000724486658},
           {-.051126670799, -.120724135695, -.001762697266},
           {-.048925582451, .124496774406, -.002065107906},
           {.050260862188, .122753560983, .004552291831}}}},
        {DftbSkSet::MioSketch,
         6000.,
         -1.0754956355,
         -1.12639651395021,
         {1.99999401579672, 1.21571611311766, .784289869788884, 1.29673532688228e-9},
         {-.010734545345, .011974605633, -.006192954470, .004952894182},
         {{{-.014017136074, -.065339633735, -.002432958646},
           {.015529510027, -.061487473461, .001291751220},
           {.014952172404, .063152526920, -.000052173601},
           {-.016464546357, .063674580276, .001193381027}}}},
        {DftbSkSet::ThreeOb,
         6000.,
         -1.0743137555,
         -1.12521464511839,
         {1.99999401559191, 1.21571544215497, .784290540956378, 1.29675010760019e-9},
         {-.010734652569, .011974709081, -.006193075234, .004953018721},
         {{{-.022389574940, -.068476168761, -.002351254357},
           {.024034114213, -.065327111092, .001097145177},
           {.022883459899, .067397254835, .000770595181},
           {-.024527999172, .066406025019, .000483513999}}}},
    };
    for (const auto& ref : cases)
    {
        SCOPED_TRACE(ref.temperature);
        DFTB0 method(DftbBoundary::cluster, ref.tables, 0, ref.temperature);
        method.calc_forces(frame);
        EXPECT_NEAR(method.last_internal_energy(), ref.internal * hartree, 1e-5);
        EXPECT_NEAR(method.last_energy(), ref.free * hartree, 1e-5);
        EXPECT_NEAR(method.last_entropy() * ref.temperature * (1.380649e-23 / 1.602176634e-19),
                    (ref.internal - ref.free) * hartree, 1e-5);
        ASSERT_EQ(method.last_occupations().size(), 4u);
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_NEAR(method.last_occupations()[i], ref.occupations[i], 1e-5);
            EXPECT_NEAR(frame.span(kAtom_charge)[i], ref.charges[i], 1e-5);
            EXPECT_NEAR(frame.span(kAtom_fx)[i], ref.forces[i][0] * force_unit, 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fy)[i], ref.forces[i][1] * force_unit, 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fz)[i], ref.forces[i][2] * force_unit, 1e-4);
        }
    }
}

namespace
{
// DFTB+ 26.1 (nompi 101), mio-1-1 H:s, SCC=No, neutral, RelativelyRobust,
// Fermi 0.01900086938073367 Ha (6000 K), IndependentKFilling=No.
// Cartesian coordinates and lattice vectors in Bohr. Use the same skew cell
// for the single H test, where all bonds are to images of the one site.
constexpr double bohr = 1. / 1.8897261245650618;
cpu::Frame periodic_hydrogen(int atoms)
{
    constexpr double xyz[][3] = {{1., 1., 1.}, {2.93, 1.06, 1.}, {2.89, 3.04, 1.09}, {.96, 3., .94}};
    auto cell = Mat3::diagonal(5.4 * bohr, 6.3 * bohr, 7.5 * bohr);
    cell(0, 1) = .45 * bohr;
    cell(0, 2) = -.31 * bohr;
    cell(1, 2) = .28 * bohr;
    cpu::Frame frame(atoms);
    frame.box = cpu::Box(cell);
    for (int i = 0; i < atoms; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = xyz[i][0] * bohr;
        frame.span(kAtom_y)[i] = xyz[i][1] * bohr;
        frame.span(kAtom_z)[i] = xyz[i][2] * bohr;
    }
    return frame;
}
} // namespace

TEST(DFTB0, CalcForcesFillsPeriodicBandsAtOneChemicalPotential)
{
    // KPointsAndWeights along x in band.out order: Gamma, (-1/3,0),
    // (-1/3,0,1/3), -1/4. Each record stores detailed.out Total energy,
    // results.tag mermin_energy, detailed.out TS divided by kT, then
    // results.tag gross_atomic_charges, forces (xyz per site), stress
    // (indices 0,4,8,1,2,5), eigenvalues and filling (band fastest).
    // Units eV, e, Angstrom and k_B using 27.211386245988 eV/Ha. The
    // derivative bounds include radial interpolation differences. Check N
    // against exact neutrality even where the reference rounds the count.
    struct Sampling
    {
        electronic::MonkhorstPack mesh;
        std::vector<double> weights;
    };
    const Sampling cases[] = {{{}, {1.}},
                              {{.mesh = {3, 1, 1}}, {2. / 3, 1. / 3}},
                              {{.mesh = {3, 1, 1}, .time_reversal = false}, {1. / 3, 1. / 3, 1. / 3}},
                              {{.mesh = {2, 1, 1}}, {1.}}};
    atv_test::Reference in("dftb0_fermi_periodic");
    auto frame = periodic_hydrogen(4);
    DFTB0 method(DftbBoundary::lattice, DftbSkSet::MioSketch, 0, 6000.);
    double folded = 0.;
    for (const auto& [mesh, weights] : cases)
    {
        SCOPED_TRACE(weights.size());
        double internal = 0.;
        double free = 0.;
        double entropy = 0.;
        std::array<double, 4> charges;
        std::array<double, 12> forces;
        std::array<double, 6> stress;
        std::vector<double> bands(4 * weights.size());
        std::vector<double> occupations(bands.size());
        std::span eps(bands);
        std::span filling(occupations);
        in(internal, free, entropy, charges, forces, stress, eps, filling);
        method.set_k_points(mesh);
        EXPECT_EQ(method.neighbor_cutoff(), 0.);
        const auto result = method.calc_energy(frame);
        EXPECT_TRUE(result.converged);
        EXPECT_GT(method.neighbor_cutoff(), 0.);
        EXPECT_NEAR(result.energy_ha * 27.211386245988, free, 1e-5);
        EXPECT_NEAR(frame.meta.get(kEnergy), free, 1e-5);
        EXPECT_NEAR(method.last_internal_energy(), internal, 1e-5);
        EXPECT_NEAR(method.last_entropy(), entropy, 1e-5);
        EXPECT_NEAR(method.last_internal_energy() - method.last_energy(),
                    6000 * (1.380649e-23 / 1.602176634e-19) * method.last_entropy(), 1e-12);
        const auto occ = method.last_occupations();
        const auto energies = method.last_eigenvalues();
        ASSERT_EQ(occ.size(), occupations.size());
        ASSERT_EQ(energies.size(), weights.size());
        double count = 0.;
        for (std::size_t k = 0; k < weights.size(); ++k)
        {
            ASSERT_EQ(energies[k].size(), 4u);
            for (std::size_t i = 0; i < 4; ++i)
            {
                const auto j = 4 * k + i;
                EXPECT_NEAR(energies[k][i], bands[j], 1e-5);
                EXPECT_NEAR(occ[j], occupations[j], 1e-5);
                count += weights[k] * occ[j];
            }
        }
        EXPECT_NEAR(count, 4., 1e-9);
        EXPECT_NEAR(method.last_electron_count(), 4., 1e-9);
        if (weights.size() == 2)
        {
            EXPECT_GT(occ[2], .1);
            EXPECT_LT(occ[2], 1.);
            EXPECT_GT(std::accumulate(occ.begin(), occ.begin() + 4, 0.), 4.3);
            EXPECT_LT(std::accumulate(occ.begin() + 4, occ.end(), 0.), 3.4);
            folded = method.last_energy();
        }
        if (weights.size() == 3)
        {
            EXPECT_NEAR(method.last_energy(), folded, 1e-12);
        }

        method.calc_forces(frame);
        EXPECT_NEAR(method.last_energy(), free, 1e-5);
        const auto q = method.last_charges();
        ASSERT_EQ(q.size(), 4u);
        EXPECT_NEAR(std::accumulate(q.begin(), q.end(), 0.), 0., 1e-9);
        for (std::size_t i = 0; i < 4; ++i)
        {
            EXPECT_NEAR(q[i], charges[i], 1e-5);
            EXPECT_NEAR(frame.span(kAtom_fx)[i], forces[3 * i], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fy)[i], forces[3 * i + 1], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fz)[i], forces[3 * i + 2], 1e-4);
        }
        const auto tensor = method.calc_stress(frame);
        EXPECT_NEAR(method.last_energy(), free, 1e-5);
        for (std::size_t i = 0; i < stress.size(); ++i)
            EXPECT_NEAR(tensor[i], stress[i], 1e-5);
    }
}

TEST(DFTB0, CalcStressAllowsOddNeutralLatticeOnlyAtPositiveTemperature)
{
    auto frame = periodic_hydrogen(1);
    DFTB0 cold(DftbBoundary::lattice);
    EXPECT_THROW(cold.calc_energy(frame), std::invalid_argument);
    DFTB0 method(DftbBoundary::lattice, DftbSkSet::MioSketch, 0, 6000.);
    method.set_k_points({.mesh = {3, 1, 1}});
    const auto stress = method.calc_stress(frame);
    // DFTB+ 26.1, same folded input and units as H4.
    EXPECT_NEAR(method.last_energy(), -7.3281850828062, 1e-5);
    EXPECT_NEAR(method.last_electron_count(), 1., 1e-9);
    const auto occ = method.last_occupations();
    ASSERT_EQ(occ.size(), 2u);
    EXPECT_NEAR(occ[0], .849137508487781, 1e-5);
    EXPECT_NEAR(occ[1], 1.30172498302444, 1e-5);
    EXPECT_NEAR((2 * occ[0] + occ[1]) / 3, 1., 1e-9);
    EXPECT_NEAR(stress[0], -.00812261681452, 1e-5);
}

TEST(DFTB0, CalcEnergyResolvesDegenerateLatticeOnlyAtPositiveTemperature)
{
    // DFTB+ 26.1, Gamma, 2 Bohr H4 square, 8 x 8 x 9 Bohr cell.
    auto frame = periodic_hydrogen(4);
    frame.box = cpu::Box::orthorhombic(8 * bohr, 8 * bohr, 9 * bohr);
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_x)[i] = (i == 1 || i == 2 ? 3 : 1) * bohr;
        frame.span(kAtom_y)[i] = (i >= 2 ? 3 : 1) * bohr;
        frame.span(kAtom_z)[i] = bohr;
    }
    DFTB0 cold(DftbBoundary::lattice);
    EXPECT_THROW(cold.calc_energy(frame), std::runtime_error);
    DFTB0 hot(DftbBoundary::lattice, DftbSkSet::MioSketch, 0, 6000.);
    hot.calc_energy(frame);
    EXPECT_NEAR(hot.last_energy(), -30.777751053536292, 1e-5);
    const auto occ = hot.last_occupations();
    ASSERT_EQ(occ.size(), 4u);
    EXPECT_NEAR(occ[1], 1.00000273491372, 1e-5);
    EXPECT_NEAR(occ[1], occ[2], 1e-12);
}
