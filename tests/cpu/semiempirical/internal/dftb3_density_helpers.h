/// @file tests/cpu/semiempirical/internal/dftb3_density_helpers.h
/// @brief One 3ob density update at fixed reference charges and checks of its results.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <optional>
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

namespace atv_test::semiempirical::dftb3
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;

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

// DFTB+ 26.1 results.tag, neutral periodic 3ob-3-1 at 0 K, H(s), C/O(sp).
// ThirdOrderFull, Damping exponent 4, HubbardDerivs H -0.1857, C -0.1492, O -0.1575.
// Atomic SCC, SCCTolerance 1e-10, MaxSCCIterations 200, EwaldTolerance 1e-13.
// Coordinates and lattice in Å times 1.8897261245650618 for Bohr input.
// mermin_energy, gross_atomic_charges and forces in eV, e and eV/Å (27.211386245988 eV/Ha).
struct KMeshPins
{
    DensityResult gamma, full, even, weighted;
    void read(atv_test::Reference& in) { in(gamma, full, even, weighted); }
};

inline const auto& kmesh_pins()
{
    // Water then diamond. Time reversal gives the same reference as the full odd mesh.
    static const auto pins = atv_test::Reference::load<std::array<KMeshPins, 2>>("dftb3_kmesh");
    return pins;
}

inline cpu::Frame distorted_diamond()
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
    return diamond;
}

inline cpu::Frame periodic_water()
{
    auto frame = make_water();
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
inline void apply_density_map(cpu::Frame& frame, const DFTB3& method,
                              cpu::semiempirical::internal::Dftb3Density& density, const DensityResult& expected,
                              bool want_forces, bool accumulate, const cpu::semiempirical::internal::DftbImages* images,
                              std::array<double, 6>* stress = nullptr, std::optional<double> cubic_ev = std::nullopt,
                              std::optional<double> internal_ev = std::nullopt,
                              std::optional<double> entropy = std::nullopt)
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
    if (entropy)
    {
        EXPECT_NEAR(energy.entropy, *entropy, 1e-5);
    }
    frame.meta.get(kEnergy) = density.frame_energy(energy.total);
    density.publish(frame, output, want_forces, accumulate, images, stress);
}

inline void update_density(cpu::Frame& frame, const DFTB3::Sampling& sampling, const DensityResult& expected,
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
} // namespace atv_test::semiempirical::dftb3
