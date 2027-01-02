/// @file tests/cpu/semiempirical/internal/test_dftb3_density_periodic_fermi.cpp
/// @brief Fermi filling, free energy and its derivatives on periodic 3ob cells.

#include <array>
#include <span>
#include <vector>

#include <gtest/gtest.h>

#include "cpu/semiempirical/internal/dftb3_density_helpers.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_test::semiempirical::dftb3;

// DFTB+ 26.1 results.tag, 3ob-3-1, neutral spin-restricted SCC, 1e-10 e,
// EwaldTolerance 1e-13, ThirdOrderFull, DampXH 4. Same basis, Hubbard
// derivatives and Bohr input as kmesh_pins. Fermi width in Ha from
// k_B = 1.380649e-23 / 1.602176634e-19 eV/K and 27.211386245988 eV/Ha.
// Each record holds mermin_energy, gross_atomic_charges, forces,
// E = 2 extrapolated0_energy - mermin_energy, S/k_B = (E-F)/k_BT,
// stress and filling. Units: eV, e, eV/angstrom, eV/angstrom^3.
// KPointsAndWeights in sampling order, folding the later of each +/-k pair.
struct ThermalPins
{
    DensityResult cell;
    double internal, entropy;
    std::array<double, 9> tensor;
    std::vector<double> occupations;

    void read(atv_test::Reference& in) { in(cell, internal, entropy, tensor, occupations); }

    void check(const cpu::Frame& frame, std::span<const double> occ, const std::array<double, 6>& stress) const
    {
        cell.expect_energy_and_charges(frame);
        cell.expect_forces(frame);
        ASSERT_EQ(occ.size(), occupations.size());
        for (std::size_t i = 0; i < occ.size(); ++i)
            EXPECT_NEAR(occ[i], occupations[i], 1e-5) << i;
        constexpr int voigt[]{0, 3, 4, 3, 1, 5, 4, 5, 2};
        for (int i = 0; i < 9; ++i)
            EXPECT_NEAR(stress[voigt[i]], tensor[i], 1e-5) << i;
    }
};

const auto& pins()
{
    static const auto data = atv_test::Reference::load<std::array<ThermalPins, 17>>("dftb3_periodic_fermi");
    return data;
}

const electronic::MonkhorstPack gamma{};
const electronic::MonkhorstPack full{{3, 1, 1}, false, false};
const electronic::MonkhorstPack folded{{3, 1, 1}};
const electronic::KPointList weighted{{{0, 0, 0}, {.25, 0, 0}}, {1, 3}};

TEST(Dftb3Density, PublishUsesCommonFermiLevelForPeriodicCells)
{
    // One density update from each independently converged set of charges.
    std::size_t index = 0;
    auto check = [&](cpu::Frame& frame, double temperature, const DFTB3::Sampling& sampling) {
        SCOPED_TRACE(index);
        const auto& pin = pins().at(index++);
        DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::lattice, temperature};
        method.set_k_points(sampling);
        cpu::semiempirical::internal::Dftb3Density density(frame, method, true);
        const double reach = method.neighbor_cutoff();
        cpu::FramePairs pairs(frame, reach, cpu::NeighborListMode::Full);
        cpu::semiempirical::internal::DftbImages images(pairs.context(), reach, units::kAngstromInBohr);
        std::array<double, 6> stress{};
        apply_density_map(frame, method, density, pin.cell, true, false, &images, &stress, std::nullopt, pin.internal,
                          pin.entropy);
        pin.check(frame, density.occupations(), stress);
    };
    auto water = periodic_water();
    check(water, 20000., gamma);
    check(water, 20000., full);
    check(water, 20000., folded);
    check(water, 20000., weighted);
    water.box = cpu::Box(water.box.cell() * .71);
    check(water, 20000., gamma);
    for (bool fold : {false, true})
        check(water, 20000., electronic::MonkhorstPack{{2, 2, 2}, false, fold});
    auto diamond = distorted_diamond();
    check(diamond, 10000., full);
    check(diamond, 10000., folded);
    check(diamond, 10000., weighted);
}

TEST(DFTB3, CalcStressUsesWeightedThermalOccupationsForHydrogenChains)
{
    // A narrow-gap dimerized chain and a one-electron primitive cell.
    // Neutral atoms are stationary by symmetry. Allow just one SCC update.
    std::size_t index = 10;
    auto check = [&](cpu::Frame& frame, double temperature, const DFTB3::Sampling& sampling) {
        SCOPED_TRACE(index);
        const auto& pin = pins().at(index++);
        DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::lattice, temperature};
        method.set_k_points(sampling);
        method.set_max_iter(1);
        method.set_convergence(1e-10);
        method.calc_forces(frame);
        const auto stress = method.calc_stress(frame);
        pin.check(frame, method.last_occupations(), stress);
        EXPECT_NEAR(method.last_internal_energy(), pin.internal, 1e-4);
        EXPECT_NEAR(method.last_entropy(), pin.entropy, 1e-5);
        EXPECT_NEAR(method.last_electron_count(), frame.nlocal(), 1e-10);
    };
    auto h2 = atv_test::semiempirical::make_h2(3.5);
    units::annotate(h2, "electronic");
    h2.box = cpu::Box::orthorhombic(7.2, 8., 8.);
    check(h2, 300., gamma);
    check(h2, 300., full);
    check(h2, 300., folded);
    check(h2, 300., weighted);
    cpu::Frame h(1);
    units::annotate(h, "electronic");
    h.span(kAtom_atomic_number)[0] = 1;
    h.span(kAtom_tag)[0] = 1;
    h.span(kAtom_x)[0] = h.span(kAtom_y)[0] = h.span(kAtom_z)[0] = 0.;
    h.box = cpu::Box::orthorhombic(2.5, 8., 8.);
    check(h, 300., folded);
    check(h, 300., weighted);
    check(h2, 0., folded);
}
} // namespace
