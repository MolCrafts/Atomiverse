/// @file tests/cpu/scf/test_gradient_result.cpp
/// @brief Unit tests of `cpu::scf::GradientResult` (cpu/scf/gradient_result.h):
///        the unit conversion and sign of `GradientResult(FromHartreeBohr, ...)`
///        and the two plain constructors.

#ifdef ATV_HAS_HF

#include <gtest/gtest.h>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/scf/gradient_result.h"

using ATV::cpu::scf::FromHartreeBohr;
using ATV::cpu::scf::GradientResult;

namespace {

TEST(GradientResult, ConstructorFromHartreeBohrConvertsUnitsAndFlipsSign) {
    // dE/dR in Hartree/Bohr. 1 Hartree = 27.211386245988 eV (CODATA 2018),
    // 1 Bohr = 0.52917721092 Angstrom (CODATA 2010).
    xt::xtensor<double, 2> gradient = {{0.1, -0.2, 0.05}};
    GradientResult g{FromHartreeBohr{}, gradient, /*energy_ha=*/-1.5};

    ASSERT_EQ(g.forces.shape()[0], 1u);
    ASSERT_EQ(g.forces.shape()[1], 3u);
    constexpr double factor = 27.211386245988 / 0.52917721092;
    EXPECT_NEAR(g.forces(0, 0), -0.1 * factor, 1e-12);
    EXPECT_NEAR(g.forces(0, 1), 0.2 * factor, 1e-12);
    EXPECT_NEAR(g.forces(0, 2), -0.05 * factor, 1e-12);
    EXPECT_NEAR(g.energy, -1.5 * 27.211386245988, 1e-12);
}

TEST(GradientResult, ConstructorDefaultIsZeroEnergyAndEmptyForces) {
    GradientResult g{};
    EXPECT_DOUBLE_EQ(g.energy, 0.0);
    EXPECT_EQ(g.forces.size(), 0u);
}

TEST(GradientResult, ConstructorFromEvStoresArgumentsVerbatim) {
    xt::xtensor<double, 2> forces_ev = {{1.0, -2.0, 3.0}, {-4.0, 5.0, -6.0}};

    GradientResult g{forces_ev, 2.0}; // eV/Angstrom, eV — verbatim

    ASSERT_EQ(g.forces.shape()[0], 2u);
    ASSERT_EQ(g.forces.shape()[1], 3u);
    EXPECT_DOUBLE_EQ(g.forces(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(g.forces(0, 1), -2.0);
    EXPECT_DOUBLE_EQ(g.forces(1, 2), -6.0);
    EXPECT_DOUBLE_EQ(g.energy, 2.0);
}

} // namespace

#endif
