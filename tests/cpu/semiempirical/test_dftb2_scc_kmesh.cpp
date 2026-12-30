/// @file tests/cpu/semiempirical/test_dftb2_scc_kmesh.cpp
/// @brief Unit tests of the k-point charge loop of DFTB2 (src/cpu/semiempirical/dftb2_scc_kmesh.cpp).

#include <cmath>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/dftb2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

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
