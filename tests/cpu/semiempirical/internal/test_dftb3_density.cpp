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
void update_density(cpu::Frame& frame, const DFTB3& method, const KMeshResult& expected, bool want_forces,
                    const units::UnitSystem* run, std::optional<double> internal_ev = std::nullopt)
{
    ASSERT_EQ(expected.charges.size(), static_cast<std::size_t>(frame.nlocal()));
    cpu::semiempirical::internal::Dftb3Density density(frame, method, want_forces);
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
    const double repulsion = density.prepare_geometry(frame, method, basis_data::k3obHubbardDerivsHa, images);
    std::vector<double> input(expected.charges.size());
    std::vector<double> output(input.size());
    std::ranges::transform(expected.charges, input.begin(), std::negate{});
    density.shift(input);
    density.diagonalize();
    EXPECT_LT(density.populations(input, output), 1e-5);
    const auto energy = density.energy_ev(output, repulsion);
    if (internal_ev)
    {
        EXPECT_NEAR(energy.internal, *internal_ev, 1e-5);
    }
    frame.meta.get(kEnergy) = density.frame_energy(energy.total);
    density.publish(frame, output, want_forces, run != nullptr, images);
}

void update_density(cpu::Frame& frame, const DFTB3::Sampling& sampling, const KMeshResult& expected,
                    bool want_forces = true, const units::UnitSystem* run = nullptr)
{
    DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_k_points(sampling);
    update_density(frame, method, expected, want_forces, run);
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

// DFTB+ 26.1 results.tag, isolated 3ob-3-1 H(s) O(sp), ThirdOrderFull,
// DampXH 4, H/O derivatives -0.1857/-0.1575 Ha, SCC 1e-10 e, Fermi k_B T in Ha.
// One density update from the reference gross charges. Units as for the mesh pins.
// Internal energy = 2 extrapolated0_energy - mermin_energy.
TEST(Dftb3Density, PopulationsUseThermalDensityForPolarMolecule)
{
    const KMeshResult cold{-110.722190495745,
                           {-.703461959231, .353554036475, .349907922756},
                           {{.749113544646, 2.176550561287, .227920615126},
                            {-.920878408740, -.338247111326, -.008888086820},
                            {.171764864094, -1.838303449961, -.219032528306}}};
    const KMeshResult hot{-110.722417644410,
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
        update_density(frame, method, pin, true, nullptr, temperature == 10000. ? -110.719941708018 : cold.energy);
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
