/// @file tests/cpu/semiempirical/test_dftb3.cpp
/// @brief Unit tests of `cpu::semiempirical::DFTB3` (cpu/semiempirical/dftb3.h):
///        periodic k-point observables, launch errors and Hubbard derivatives.
///        Table pins: basis_data/test_dftb_3ob_hubbard_derivs.cpp.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_hubbard_derivs.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_density.h"
#include "atomiverse/cpu/units/frame.h"

#include "cpu/record/mrec_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"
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
    EXPECT_EQ(d3.hubbard_du_ha()[1], 0);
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

namespace
{
// DFTB+ 26.1 results.tag, neutral periodic 3ob-3-1 at 0 K, H(s), C/O(sp).
// ThirdOrderFull, Damping exponent 4, HubbardDerivs H -0.1857, C -0.1492, O -0.1575.
// Atomic SCC, SCCTolerance 1e-10, MaxSCCIterations 200, EwaldTolerance 1e-13.
// Coordinates and lattice in Å times 1.8897261245650618 for Bohr input.
// mermin_energy, gross_atomic_charges and forces in eV, e and eV/Å (27.211386245988 eV/Ha).
struct KMeshResult
{
    double energy;
    std::vector<double> charges;
    std::vector<std::array<double, 3>> forces;

    void read(atv_test::Reference& in) { in(energy, charges, forces); }

    void expect_energy_and_charges(const cpu::Frame& frame) const
    {
        EXPECT_NEAR(frame.meta.get(kEnergy), energy, 1e-5);
        ASSERT_EQ(charges.size(), static_cast<std::size_t>(frame.nlocal()));
        double total = 0.;
        for (std::size_t i = 0; i < charges.size(); ++i)
        {
            const double charge = frame.span(kAtom_charge)[i];
            EXPECT_NEAR(charge, charges[i], 1e-5) << "atom " << i;
            total += charge;
        }
        EXPECT_LT(std::abs(total), 1e-9);
    }

    void expect_forces(const cpu::Frame& frame) const
    {
        ASSERT_EQ(forces.size(), static_cast<std::size_t>(frame.nlocal()));
        std::size_t axis = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            double total = 0.;
            for (std::size_t i = 0; i < forces.size(); ++i)
            {
                const double force = frame.span(key)[i];
                EXPECT_NEAR(force, forces[i][axis], 1e-4) << "atom " << i << ", axis " << axis;
                total += force;
            }
            EXPECT_NEAR(total, 0., 1e-9);
            ++axis;
        }
    }
};

struct KMeshPins
{
    KMeshResult gamma, full, even, weighted;
    void read(atv_test::Reference& in) { in(gamma, full, even, weighted); }
};

const auto& kmesh_pins()
{
    // Water then diamond. Time reversal gives the same reference as the full odd mesh.
    static const auto pins = atv_test::Reference::load<std::array<KMeshPins, 2>>("dftb3_kmesh");
    return pins;
}

cpu::Frame periodic_water()
{
    auto frame = qm::make_water();
    units::annotate(frame, "electronic");
    auto cell = Mat3::diagonal(4.8, 4.9, 5.1);
    cell(0, 1) = .41;
    cell(0, 2) = -.27;
    cell(1, 2) = .31;
    frame.box = cpu::Box(cell);
    constexpr double xyz[3][3] = {{.25, .35, .45}, {1.23, .37, .42}, {-.01, 1.31, .57}};
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    return frame;
}

// One application of the charge map at the external fixed point. No mixer
// or SCC driver participates. Contract the resulting density and output
// populations, so a wrong update cannot pass by echoing the input charges.
void update_density(cpu::Frame& frame, const DFTB3::Sampling& sampling, const KMeshResult& expected,
                    bool want_forces = true, const units::UnitSystem* run = nullptr)
{
    ASSERT_EQ(expected.charges.size(), static_cast<std::size_t>(frame.nlocal()));
    DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_k_points(sampling);
    cpu::semiempirical::internal::Dftb3Density density(frame, method);
    std::optional<cpu::NeighborList<>> neighbor;
    std::optional<cpu::FramePairs> pairs;
    std::optional<cpu::semiempirical::internal::DftbImages> rows;
    if (method.as_neighbor_consumer())
    {
        const double reach = method.neighbor_cutoff() / density.angstrom_per_length();
        if (run)
        {
            neighbor.emplace(run->length_from_angstrom(method.neighbor_cutoff()), .3);
            pairs.emplace(frame, *neighbor);
        }
        else
        {
            pairs.emplace(frame, reach, cpu::NeighborListMode::Full);
        }
        rows.emplace(pairs->context(), reach, density.angstrom_per_length() * units::kAngstromInBohr);
    }
    const auto* images = rows ? &*rows : nullptr;
    const double repulsion = density.prepare_geometry(frame, method, images);
    std::vector<double> input(expected.charges.size());
    std::vector<double> output(input.size());
    std::ranges::transform(expected.charges, input.begin(), std::negate{});
    density.shift(input);
    density.diagonalize();
    EXPECT_LT(density.populations(input, output), 1e-5);
    frame.meta.get(kEnergy) = density.frame_energy(density.energy_ev(output, repulsion).total);
    density.publish(frame, output, want_forces, run != nullptr, images);
}
} // namespace

TEST(Dftb3Density, PopulationsMatchPeriodicKPointQuadratures)
{
    cpu::Frame diamond(8);
    units::annotate(diamond, "electronic");
    diamond.box = cpu::Box::cubic(3.567);
    constexpr double xyz[8][3] = {{0, 0, 0},
                                  {.037, 1.7605000000000002, 1.8025},
                                  {1.7835, 0, 1.7835},
                                  {1.7835, 1.7835, 0},
                                  {.89175, .89175, .89175},
                                  {.89175, 2.67525, 2.67525},
                                  {2.67525, .89175, 2.67525},
                                  {2.67525, 2.67525, .89175}};
    for (int i = 0; i < diamond.nlocal(); ++i)
    {
        diamond.span(kAtom_atomic_number)[i] = 6;
        diamond.span(kAtom_tag)[i] = i + 1;
        diamond.span(kAtom_x)[i] = xyz[i][0];
        diamond.span(kAtom_y)[i] = xyz[i][1];
        diamond.span(kAtom_z)[i] = xyz[i][2];
    }
    const auto check_cell = [](const cpu::Frame& cell, const KMeshPins& pins) {
        SCOPED_TRACE(cell.nlocal());
        const auto check = [&](std::string_view name, const DFTB3::Sampling& sampling, const KMeshResult& expected) {
            SCOPED_TRACE(name);
            auto frame = cell;
            update_density(frame, sampling, expected);
            expected.expect_energy_and_charges(frame);
            expected.expect_forces(frame);
            if (name != "gamma")
            {
                EXPECT_GT(std::abs(frame.meta.get(kEnergy) - pins.gamma.energy), 1e-3);
            }
        };
        check("gamma", electronic::KPointList{{{0, 0, 0}}, {7}}, pins.gamma);
        check("full", electronic::MonkhorstPack{{3, 1, 1}, false, false}, pins.full);
        check("folded", electronic::MonkhorstPack{{3, 1, 1}}, pins.full);
        check("even", electronic::MonkhorstPack{{2, 1, 1}, false, false}, pins.even);
        check("weighted", electronic::KPointList{{{0, 0, 0}, {.25, 0, 0}}, {1, 3}}, pins.weighted);
    };
    check_cell(periodic_water(), kmesh_pins()[0]);
    check_cell(diamond, kmesh_pins()[1]);
}

TEST(Dftb3Density, PublishPreservesForcesAcrossCellBoundaries)
{
    const auto& expected = kmesh_pins()[0].full;
    for (bool oxygen_only : {true, false})
    {
        SCOPED_TRACE(oxygen_only);
        auto frame = periodic_water();
        for (int i = 0; i < (oxygen_only ? 1 : frame.nlocal()); ++i)
        {
            frame.span(kAtom_x)[i] += oxygen_only ? .41 : 4.75;
            frame.span(kAtom_y)[i] += oxygen_only ? 4.9 : -.8;
            frame.span(kAtom_z)[i] += oxygen_only ? 0. : 5.03;
        }
        update_density(frame, electronic::MonkhorstPack{{3, 1, 1}}, expected);
        expected.expect_forces(frame);
        for (int i = 0; i < frame.nlocal(); ++i)
            frame.span(kAtom_fx)[i] = 42.;
        update_density(frame, electronic::MonkhorstPack{{3, 1, 1}}, expected, false);
        for (int i = 0; i < frame.nlocal(); ++i)
            EXPECT_EQ(frame.span(kAtom_fx)[i], 42.);
        expected.expect_energy_and_charges(frame);
    }
}

TEST(Dftb3Density, PublishUsesFullImageRowsInFrameUnits)
{
    const auto& expected = kmesh_pins()[0].full;
    for (std::string_view style : {"metal", "electron"})
    {
        SCOPED_TRACE(style);
        auto frame = units::convert(periodic_water(), style);
        const auto run = units::from_style(style);
        update_density(frame, electronic::MonkhorstPack{{3, 1, 1}}, expected, true, &run);
        const auto result = units::convert(frame, "electronic");
        expected.expect_energy_and_charges(result);
        expected.expect_forces(result);
    }
}
