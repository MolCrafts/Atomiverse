/// @file tests/cpu/semiempirical/internal/test_dftb3_density.cpp
/// @brief Molecular and periodic 3ob density and forces at fixed reference charges.

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <optional>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_hubbard_derivs.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_density.h"
#include "atomiverse/cpu/units/frame.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

namespace
{
// DFTB+ 26.1 results.tag, neutral periodic 3ob-3-1 at 0 K, H(s), C/O(sp).
// ThirdOrderFull, Damping exponent 4, HubbardDerivs H -0.1857, C -0.1492, O -0.1575.
// Atomic SCC, SCCTolerance 1e-10, MaxSCCIterations 200, EwaldTolerance 1e-13.
// Coordinates and lattice in Å times 1.8897261245650618 for Bohr input.
// mermin_energy, gross_atomic_charges and forces in eV, e and eV/Å (27.211386245988 eV/Ha).
struct DensityResult
{
    double energy;
    std::vector<double> charges;
    std::vector<std::array<double, 3>> forces;

    void read(atv_test::Reference& in) { in(energy, charges, forces); }

    void expect_energy_and_charges(const cpu::Frame& frame, int charge_e = 0) const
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
        EXPECT_LT(std::abs(total - charge_e), 1e-9);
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
    DensityResult gamma, full, even, weighted;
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
void apply_density_map(cpu::Frame& frame, const DFTB3& method, cpu::semiempirical::internal::Dftb3Density& density,
                       const DensityResult& expected, bool want_forces, bool accumulate,
                       const cpu::semiempirical::internal::DftbImages* images, std::array<double, 6>* stress = nullptr,
                       std::optional<double> cubic_ev = std::nullopt, std::optional<double> internal_ev = std::nullopt)
{
    ASSERT_EQ(expected.charges.size(), static_cast<std::size_t>(frame.nlocal()));
    const double repulsion = density.prepare_geometry(frame, method, basis_data::k3obHubbardDerivsHa, images);
    std::vector<double> input(expected.charges.size());
    std::vector<double> output(input.size());
    std::ranges::transform(expected.charges, input.begin(), std::negate{});
    density.shift(input);
    density.diagonalize();
    EXPECT_LT(density.populations(input, output), 1e-5);
    const auto energy = density.energy_ev(output, repulsion);
    if (cubic_ev)
    {
        EXPECT_NEAR(energy.third, *cubic_ev, 1e-5);
    }
    if (internal_ev)
    {
        EXPECT_NEAR(energy.internal, *internal_ev, 1e-5);
    }
    frame.meta.get(kEnergy) = density.frame_energy(energy.total);
    density.publish(frame, output, want_forces, accumulate, images, stress);
}

void update_density(cpu::Frame& frame, const DFTB3::Sampling& sampling, const DensityResult& expected,
                    bool want_forces = true, const units::UnitSystem* run = nullptr,
                    std::array<double, 6>* stress = nullptr, DftbBoundary boundary = DftbBoundary::lattice,
                    int charge = 0, DftbThirdOrder order = DftbThirdOrder::full,
                    std::optional<double> cubic_ev = std::nullopt)
{
    DFTB3 method{DftbSkSet::ThreeOb, boundary, charge};
    method.set_third_order(order);
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_k_points(sampling);
    cpu::semiempirical::internal::Dftb3Density density(frame, method, want_forces || stress != nullptr);
    std::optional<cpu::NeighborList<>> neighbor;
    std::optional<cpu::FramePairs> pairs;
    std::optional<cpu::semiempirical::internal::DftbImages> rows;
    if (method.as_neighbor_consumer() || stress != nullptr)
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
    apply_density_map(frame, method, density, expected, want_forces, run != nullptr, images, stress, cubic_ev);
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
        const auto check = [&](std::string_view name, const DFTB3::Sampling& sampling, const DensityResult& expected) {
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

// DFTB+ 26.1, same settings as kmesh_pins. results.tag stress
// [Ha/Bohr^3] times 27.211386245988 * 1.8897261245650618^3. The second
// crystal compresses every lattice vector at fixed Cartesian coordinates.
TEST(Dftb3Density, PublishMatchesAllStressEntriesInShearedPolarCells)
{
    const DensityResult compressed{-109.9574445944139,
                                   {-.81026701825885, .41363933145921, .39662768679963},
                                   {{2.1471912149916, 2.92687228562578, .19119137316295},
                                    {-2.22478842341809, -.41268436911824, -.07916076245549},
                                    {.07759720842649, -2.51418791650754, -.11203061070746}}};
    const auto check = [](double scale, const DensityResult& pins, const std::array<double, 9>& tensor,
                          const electronic::MonkhorstPack& mesh = {}) {
        auto frame = periodic_water();
        frame.box = cpu::Box(frame.box.cell() * scale);
        std::array<double, 6> stress{};
        frame.meta.get(kStress).fill(42.);
        update_density(frame, mesh, pins, true, nullptr, &stress);
        pins.expect_energy_and_charges(frame);
        pins.expect_forces(frame);
        constexpr int voigt[]{0, 3, 4, 3, 1, 5, 4, 5, 2};
        for (int i = 0; i < 9; ++i)
        {
            EXPECT_NEAR(stress[voigt[i]], tensor[i], 1e-5) << i;
            EXPECT_NEAR(frame.meta.get(kStress)[voigt[i]], stress[voigt[i]] * frame.box.volume(), 1e-12);
        }
    };
    check(1., kmesh_pins()[0].gamma,
          {-.00680607346059, .00174966956444, .00043476845888, .00174966933508, -.01473264318149, -.00165337034597,
           .00043476848981, -.00165337044524, -.00003690838463});
    check(.71, compressed,
          {.04076704276108, .01490464160047, .00145531414458, .01490464074911, -.00281102016791, -.00631119782671,
           .00145531422060, -.00631119809365, .00790953601047});

    // DFTB+ 26.1 KPointsAndWeights: all eight triples (±1/4, ±1/4, ±1/4)
    // with equal weights, or just the four with negative first component.
    // The compressed cell brings oxygen self-images inside the orbital cutoff.
    const DensityResult shifted{-110.95162476087377,
                                {-.759060900393974, .382357080716533, .376703819677440},
                                {{.280684920167553, 1.787209039701422, .214864731542478},
                                 {-.602907993848327, -.288334776339789, -.017932610956340},
                                 {.322223073680792, -1.498874263361632, -.196932120586136}}};
    for (bool folded : {false, true})
    {
        SCOPED_TRACE(folded);
        check(.71, shifted,
              {-.027837477094923, .004685645535242, .001079841240449, .004685644929396, -.046826132719619,
               -.003622684772476, .001079841324419, -.003622685041144, -.000418858138010},
              electronic::MonkhorstPack{{2, 2, 2}, false, folded});
    }
}

TEST(Dftb3Density, PublishPreservesIntensiveStressWhenReplicatingBeyondOrbitalRange)
{
    // DFTB+ 26.1, same Gamma deck, lattice below [Å]. Repeating along
    // a beyond the SK cutoff avoids changing the effective band sampling.
    const auto water = periodic_water();
    std::array<double, 6> reference{};
    for (int copies : {1, 2})
    {
        cpu::Frame frame(3 * copies);
        units::annotate(frame, "electronic");
        auto cell = water.box.cell() * 2.5;
        cell(0, 0) = 16. * copies;
        frame.box = cpu::Box(cell);
        DensityResult pins{};
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = water.span(kAtom_atomic_number)[i % 3];
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                frame.span(key)[i] = water.span(key)[i % 3];
            const int copy = i / 3;
            frame.span(kAtom_x)[i] += 16. * copy;
            frame.span(kAtom_fx)[i] = 42.;
        }
        for (int i = 0; i < copies; ++i)
            pins.charges.insert(pins.charges.end(), {-.70422149237589, .35373295437370, .35048853800219});
        std::array<double, 6> stress{};
        update_density(frame, electronic::MonkhorstPack{}, pins, false, nullptr, &stress);
        for (int i = 0; i < frame.nlocal(); ++i)
            EXPECT_EQ(frame.span(kAtom_fx)[i], 42.);
        if (copies == 1)
        {
            reference = stress;
            EXPECT_NEAR(stress[0], -.000379331655245, 1e-5);
        }
        else
        {
            for (int i = 0; i < 6; ++i)
                EXPECT_NEAR(stress[i], reference[i], 1e-9);
        }
    }
}

TEST(Dftb3Density, PublishRefreshesTheSameWorkspaceOnDisplacedWater)
{
    // DFTB+ 26.1, 3ob-3-1 ThirdOrderFull, H(s), O(sp), HubbardDerivs -0.1857,
    // -0.1575 Ha, damping 4, 0 K, SCCTolerance 1e-10 e. VelocityVerlet from rest,
    // step 0.1 fs, O 15.9994 amu, H 1.00794 amu. Input in Bohr from positions
    // (5,5,5), (5.98,5.02,4.97), (4.74,5.96,5.12) in angstroms.
    // Snapshots 2 and 4: geo_end.gen and results.tag extrapolated0_energy
    // (potential only), gross_atomic_charges, forces in atomic units.
    auto frame = qm::make_water();
    units::annotate(frame, "metal");
    DFTB3 method{DftbSkSet::ThreeOb};
    cpu::semiempirical::internal::Dftb3Density density(frame, method, true);
    const auto check = [&](const std::array<std::array<double, 3>, 3>& xyz, DensityResult expected) {
        // Undo the writer's angstrom per Bohr before converting to run units.
        constexpr double scale = units::kBohrInAngstrom / 0.529177249;
        for (int i = 0; i < 3; ++i)
        {
            frame.span(kAtom_x)[i] = xyz[i][0] * scale;
            frame.span(kAtom_y)[i] = xyz[i][1] * scale;
            frame.span(kAtom_z)[i] = xyz[i][2] * scale;
        }
        expected.energy *= units::kHartreeInEv;
        for (auto& atom : expected.forces)
        {
            for (auto& component : atom)
                component *= units::kHartreeInEv * units::kAngstromInBohr;
        }
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::fill_n(frame.span(key).data(), 3, 0.);
        apply_density_map(frame, method, density, expected, true, true, nullptr);
        expected.expect_energy_and_charges(frame);
        expected.expect_forces(frame);
    };
    check({{{5.000009389, 5.000026591, 5.000003107},
            {5.979824299, 5.019935612, 4.969998651},
            {4.740033145, 5.959648798, 5.119958474}}},
          {-4.06899876678418,
           {-0.703529881503282, 0.353570439608368, 0.349959441894914},
           {{0.0144943210383399, 0.0420657734700780, 0.00440443865900199},
            {-0.0177691972587001, -0.00657144924518548, -0.000176687361614084},
            {0.00327487622036016, -0.0354943242248925, -0.00422775129738791}}});
    check({{{5.000036386, 5.000104961, 5.000011312},
            {5.979298640, 5.019741489, 4.969993457},
            {4.740130269, 5.958598928, 5.119833414}}},
          {-4.06909682621164,
           {-0.703732003174976, 0.353619225783697, 0.350112777391279},
           {{0.0142748057067828, 0.0412814708568902, 0.00432064632461435},
            {-0.0173533242380737, -0.00655223622151650, -0.000188173247264259},
            {0.00307851853129083, -0.0347292346353738, -0.00413247307735009}}});
}

// DFTB+ 26.1 results.tag, molecular 3ob-3-1 GenFormat coordinates [Å] below.
// Charge +/-1 e, 0 K, SCC tolerance 1e-10 e, ThirdOrderFull, DampXH exponent 4,
// H(s), C/N/O(sp), HubbardDerivs H -0.1857 C -0.1492 N -0.1535 O -0.1575 Ha.
// mermin_energy, gross_atomic_charges and forces converted with 27.211386245988 eV/Ha
// and 1.8897261245650618 Bohr/Å. Absolute limits include coordinate conversion
// and tabulation errors. The total charge should close to roundoff.
TEST(Dftb3Density, PopulationsAndForcesMatchMolecularIons)
{
    auto check = [](int charge, const std::vector<int>& species, const std::vector<std::array<double, 3>>& xyz,
                    const DensityResult& expected) {
        SCOPED_TRACE(charge);
        cpu::Frame frame(static_cast<int>(species.size()));
        units::annotate(frame, "electronic");
        for (std::size_t a = 0; a < species.size(); ++a)
        {
            frame.span(kAtom_atomic_number)[a] = species[a];
            frame.span(kAtom_x)[a] = xyz[a][0];
            frame.span(kAtom_y)[a] = xyz[a][1];
            frame.span(kAtom_z)[a] = xyz[a][2];
        }
        update_density(frame, electronic::MonkhorstPack{{1, 1, 1}}, expected, true, nullptr, nullptr,
                       DftbBoundary::cluster, charge);
        expected.expect_energy_and_charges(frame, charge);
        expected.expect_forces(frame);
    };
    // Ammonium, eight electrons.
    check(1, {7, 1, 1, 1, 1}, {{0, 0, 0}, {.62, .60, .56}, {-.59, -.61, .63}, {-.62, .54, -.59}, {.55, -.58, -.61}},
          {-98.2152302811509,
           {-.1183860234216, .2830114230474, .2824763342694, .2772955249748, .2756027411299},
           {{-.748217173648, -.592139244897, 1.156508872993},
            {-.165131363948, -.006904259998, -.083680850121},
            {.689431560346, .633615660421, -.588338624089},
            {-.282300313318, .485941626671, -.146038010454},
            {.506217290569, -.520513782197, -.338451388329}}});
    // Acetate, 24 electrons.
    check(-1, {6, 6, 8, 8, 1, 1, 1},
          {{0, 0, 0},
           {1.52, .02, .01},
           {2.16, 1.08, -.04},
           {2.13, -1.1, .07},
           {-.36, .98, .14},
           {-.39, -.62, .83},
           {-.33, -.39, -.96}},
          {-305.7620436830228,
           {-.4077447602082, .8779371043624, -.8171269274599, -.8706737645624, .0749994910112, .0685997465081,
            .0740091103487},
           {{-.514279068201, -.778169405237, .421679414586},
            {1.611709105424, -2.045467124561, .220322960585},
            {.217152948654, 3.391284821514, -.190004680180},
            {-.523947191030, -1.661434269061, .058427677415},
            {-.619259186250, .977598640189, -.010298569277},
            {.114077454957, .168441743275, -.584958223598},
            {-.285454063554, -.052254406118, .084831420470}}});
}

// DFTB+ 26.1, results.tag, asymmetric water dimer below in Å, 3ob-3-1,
// 0 K, SCCTolerance 1e-10 e, Damping 4, HubbardDerivs H -0.1857, O -0.1575 Ha.
// ThirdOrder=Yes with ThirdOrderFull=No, then the reverse. Periodic at Gamma.
// The slope of mermin_energy under a common scale on HubbardDerivs is E3 by
// stationarity. Central differences at 1 +/- 0.0001 and half that step agree
// within 1e-8 eV. As above, allow 1e-5 eV, 1e-5 e and 1e-4 eV/Å for the
// charge update, printed precision, unit conversion and SK derivatives.
TEST(Dftb3Density, PopulationsDistinguishDiagonalAndFullThirdOrder)
{
    cpu::Frame frame(6);
    units::annotate(frame, "electronic");
    constexpr double xyz[][3] = {{0, 0, 0},         {.98, .02, -.03}, {-.26, .96, .12},
                                 {2.85, .08, -.06}, {3.16, .82, .48}, {3.20, -.72, .32}};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i % 3 == 0 ? 8 : 1;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    const auto check = [&](DftbBoundary boundary, DftbThirdOrder order, double cubic, const DensityResult& pin) {
        SCOPED_TRACE(cubic);
        update_density(frame, electronic::KPointList{{{0, 0, 0}}, {1}}, pin, true, nullptr, nullptr, boundary, 0, order,
                       cubic);
        pin.expect_energy_and_charges(frame);
        pin.expect_forces(frame);
    };
    check(DftbBoundary::cluster, DftbThirdOrder::diagonal, -.45611273649,
          {-221.85274400838,
           {-.785177248467, .397711310380, .365599979313, -.749986157178, .382099996368, .389752119584},
           {{.229469299, 2.280473831, .366630926},
            {-.482632066, -.352503245, -.151370758},
            {.230645124, -1.963345021, -.274485176},
            {.161258870, .681290730, .480812072},
            {-.177500615, -.286179936, -.385623518},
            {.038759387, -.359736359, -.035963546}}});
    check(DftbBoundary::cluster, DftbThirdOrder::full, -.23315870578,
          {-221.68020524215,
           {-.749471581528, .379113069965, .347736005063, -.711686404614, .363003845292, .371305065823},
           {{.216846865, 2.172158216, .344387211},
            {-.456877333, -.356801447, -.149702644},
            {.186137207, -1.846744335, -.256144476},
            {.096141328, .671810645, .382880122},
            {-.132205389, -.206830677, -.326235337},
            {.089957322, -.433592401, .004815124}}});
    frame.box = cpu::Box(Mat3::diagonal(14., 15., 16.) * units::kBohrInAngstrom);
    check(DftbBoundary::lattice, DftbThirdOrder::diagonal, -.46712659426,
          {-221.90105253531,
           {-.792513475725, .402950476405, .367099244083, -.754897741201, .384254841666, .393106654771},
           {{.114162846, 2.252677112, .380407606},
            {-.393286739, -.342006934, -.149969097},
            {.275895763, -1.943725881, -.282436304},
            {.024322164, .684601510, .470439721},
            {-.135194870, -.299566056, -.382652174},
            {.114100835, -.351979752, -.035789752}}});
}

// DFTB+ 26.1 results.tag, isolated 3ob-3-1 H(s) O(sp), ThirdOrderFull,
// DampXH 4, H/O derivatives -0.1857/-0.1575 Ha, SCC 1e-10 e, Fermi k_B T in Ha.
// One density update from the reference gross charges. Units as for the mesh pins.
// Internal energy = 2 extrapolated0_energy - mermin_energy.
TEST(Dftb3Density, PopulationsUseThermalDensityForPolarMolecule)
{
    const DensityResult cold{-110.722190495745,
                             {-.703461959231, .353554036475, .349907922756},
                             {{.749113544646, 2.176550561287, .227920615126},
                              {-.920878408740, -.338247111326, -.008888086820},
                              {.171764864094, -1.838303449961, -.219032528306}}};
    const DensityResult hot{-110.722417644410,
                            {-.703388288182, .353527556872, .349860731310},
                            {{.747327349747, 2.171515585873, .227395127792},
                             {-.918594981457, -.337539515311, -.008881267463},
                             {.171267631710, -1.833976070562, -.218513860330}}};
    for (double temperature : {0., 300., 10000.})
    {
        SCOPED_TRACE(temperature);
        auto frame = qm::make_water();
        units::annotate(frame, "electronic");
        constexpr double xyz[3][3] = {{0., 0., 0.}, {.98, .02, -.03}, {-.26, .96, .12}};
        for (int a = 0; a < 3; ++a)
        {
            frame.span(kAtom_x)[a] = xyz[a][0];
            frame.span(kAtom_y)[a] = xyz[a][1];
            frame.span(kAtom_z)[a] = xyz[a][2];
        }
        const auto& pin = temperature == 10000. ? hot : cold;
        DFTB3 method(DftbSkSet::ThreeOb, temperature);
        cpu::semiempirical::internal::Dftb3Density density(frame, method, true);
        apply_density_map(frame, method, density, pin, true, false, nullptr, nullptr, std::nullopt,
                          temperature == 10000. ? -110.719941708018 : cold.energy);
        pin.expect_energy_and_charges(frame);
        pin.expect_forces(frame);
    }
}

// DFTB+ 26.1 results.tag, isolated 3ob-3-1 H(s), C/O(sp), ThirdOrderFull,
// DampXH 4, published derivatives, SCC 1e-10 e, Fermi 0 K. Coordinates in
// Angstrom times 1.8897261245650618 for Bohr input. Neutral charges are
// stationary by symmetry. Check a single density update without mixing.
TEST(Dftb3Density, DiagonalizeSharesOnlyTheDegenerateFrontierAtZeroTemperature)
{
    const DFTB3 method(DftbSkSet::ThreeOb, 0.);
    auto check = [&](cpu::Frame& frame, const std::vector<double>& filling, double free_ev, double fx, double fy) {
        units::annotate(frame, "electronic");
        cpu::semiempirical::internal::Dftb3Density density(frame, method, true);
        const double repulsion = density.prepare_geometry(frame, method, basis_data::k3obHubbardDerivsHa);
        const std::vector<double> neutral(frame.nlocal());
        std::vector<double> next(neutral.size());
        density.shift(neutral);
        density.diagonalize();
        const auto occ = density.occupations();
        ASSERT_EQ(occ.size(), filling.size());
        for (std::size_t i = 0; i < occ.size(); ++i)
        {
            EXPECT_NEAR(occ[i], filling[i], 1e-5) << "orbital " << i;
        }
        EXPECT_LT(density.populations(neutral, next), 1e-5);
        EXPECT_NEAR(density.energy_ev(next, repulsion).total, free_ev, 1e-5);
        density.publish(frame, next, true, false, nullptr);
        EXPECT_NEAR(frame.span(kAtom_fx)[0], fx, 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fy)[0], fy, 1e-4);
    };

    auto hydrogen = qm::make_h2(12.);
    check(hydrogen, {1., 1.}, -12.985296040154, 0., 0.);
    auto oxygen = qm::make_h2(1.21);
    oxygen.span(kAtom_atomic_number)[0] = oxygen.span(kAtom_atomic_number)[1] = 8;
    check(oxygen, {2., 2., 2., 2., 2., 1., 1., 0.}, -175.475033774800, -.060395580574, 0.);
    cpu::Frame carbon(1);
    carbon.span(kAtom_atomic_number)[0] = 6;
    carbon.span(kAtom_x)[0] = carbon.span(kAtom_y)[0] = carbon.span(kAtom_z)[0] = 0.;
    check(carbon, {2., .666666668348, .666666668348, .666666668348}, -38.054952141418, 0., 0.);

    // Distort the square along y to lift the twofold degeneracy.
    cpu::Frame h4(4);
    for (int i = 0; i < 4; ++i)
    {
        h4.span(kAtom_atomic_number)[i] = 1;
        h4.span(kAtom_x)[i] = i < 2 ? 0. : 1.;
        h4.span(kAtom_y)[i] = i % 2 ? 1. : 0.;
        h4.span(kAtom_z)[i] = 0.;
    }
    check(h4, {2., 1., 1., 0.}, -28.755446546099, -2.783496135387, -2.783496135387);
    h4.span(kAtom_y)[1] = h4.span(kAtom_y)[3] = 1.01;
    check(h4, {2., 2., 0., 0.}, -28.952940017667, 4.432254352338, -9.706102471322);
}
