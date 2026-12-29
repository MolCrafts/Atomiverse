/// @file tests/cpu/semiempirical/test_dftb2_forces.cpp
/// @brief Unit tests of the analytic gradient and stress of DFTB2 (src/cpu/semiempirical/dftb2_forces.cpp).

#include <array>
#include <cmath>
#include <optional>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include "cpu/semiempirical/dftb2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(DFTB2, ForcesUsesOnlyCentralPairsForClusters)
{
    for (int multiplicity : {1, 3})
    {
        auto large = qm::make_h2(0.74);
        auto small = qm::make_h2(0.74);
        small.box = cpu::Box::cubic(1.48);
        DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, multiplicity});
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
            DFTB2 d = qm::one_cycle(DFTB2{sk, boundary});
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
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch});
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
        auto f = qm::make_o2(1.21 * (1 + xx));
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
