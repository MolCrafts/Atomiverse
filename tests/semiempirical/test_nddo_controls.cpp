/// @file tests/semiempirical/test_nddo_controls.cpp
/// @brief Unit tests of `NddoControls` (semiempirical/nddo_controls.h).

#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/semiempirical/nddo_controls.h"

using ATV::semiempirical::NddoControls;
using ATV::semiempirical::SemiEmpiricalMethod;

TEST(NddoControls, ConstructorSetsDefaults)
{
    const NddoControls c(SemiEmpiricalMethod::RM1, -1, 1);
    EXPECT_EQ(c.method(), SemiEmpiricalMethod::RM1);
    EXPECT_EQ(c.charge(), -1);
    EXPECT_EQ(c.multiplicity(), 1);
    EXPECT_EQ(c.max_iter(), 200);
    EXPECT_EQ(c.density_tol(), 1e-8);
    EXPECT_EQ(c.energy_tol(), 1e-10);
}

TEST(NddoControls, SetConvergenceDerivesEnergyTolerance)
{
    NddoControls c(SemiEmpiricalMethod::AM1, 0, 1);
    c.set_convergence(1e-5);
    EXPECT_DOUBLE_EQ(c.energy_tol(), 1e-7);
    c.set_convergence(1e-12);
    EXPECT_EQ(c.energy_tol(), 1e-10);
    c.set_convergence(1e-5, 1e-12);
    EXPECT_EQ(c.energy_tol(), 1e-12);
}

TEST(NddoControls, SetConvergenceCapsOnlyLooseOpenShellDensityTolerance)
{
    NddoControls c(SemiEmpiricalMethod::AM1, 0, 2);
    c.set_convergence(1e-10, 1e-12);
    EXPECT_EQ(c.density_tol(), 1e-13);
    EXPECT_EQ(c.energy_tol(), 1e-12);
    c.set_convergence(1e-14);
    EXPECT_EQ(c.density_tol(), 1e-14);
}

TEST(NddoControls, SetConvergenceRejectsInvalidValuesAndKeepsPrevious)
{
    NddoControls c(SemiEmpiricalMethod::AM1, 0, 1);
    c.set_convergence(1e-11, 1e-13);
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(c.set_convergence(bad), std::invalid_argument);
        EXPECT_THROW(c.set_convergence(1e-8, bad), std::invalid_argument);
    }
    EXPECT_EQ(c.density_tol(), 1e-11);
    EXPECT_EQ(c.energy_tol(), 1e-13);
}

TEST(NddoControls, SetMaxIterRejectsZero)
{
    NddoControls c(SemiEmpiricalMethod::AM1, 0, 1);
    EXPECT_THROW(c.set_max_iter(0), std::invalid_argument);
    c.set_max_iter(700);
    EXPECT_EQ(c.max_iter(), 700);
}
