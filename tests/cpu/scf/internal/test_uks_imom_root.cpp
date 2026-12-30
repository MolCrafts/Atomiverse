/// @file tests/cpu/scf/internal/test_uks_imom_root.cpp
/// @brief Analytic occupied projections in an orthonormal two-orbital basis.
#include "atomiverse/cpu/scf/internal/uks_imom_root.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

namespace
{
using namespace ATV::cpu::scf;
using Spin = SlaterDeterminant::Spin;
using ATV::cpu::scf::internal::validate_imom_root;

class UksImomRoot : public ::testing::Test
{
  protected:
    const RealMatrix identity = {{1., 0.}, {0., 1.}};
    const RealMatrix swapped = {{0., 1.}, {1., 0.}};
    const RealVector energies = {-1., 1.};
    const RealVector first = {1., 0.};
    const RealVector second = {0., 1.};
    const SlaterDeterminant ground{identity, energies, first, 1, swapped, energies, first, 1};
    const SlaterDeterminant excited{identity, energies, first, 1, swapped, energies, second, 1};
    DeltaScfResult result;
};

TEST_F(UksImomRoot, ValidateImomRootRetainsBetaParticle)
{
    // Beta occupied e2 -> e1. Alpha keeps e1, which is its original hole.
    result.delta_e_ev = 1.;
    validate_imom_root(identity, ground, excited, Spin::beta, 0, 1, result);
    EXPECT_EQ(result.particle_character, 1.);
    EXPECT_EQ(result.hole_character, 0.);
    EXPECT_THROW(validate_imom_root(identity, ground, excited, Spin::alpha, 0, 1, result), std::runtime_error);
}

TEST_F(UksImomRoot, ValidateImomRootRejectsCollapseAndEqualWeights)
{
    result.delta_e_ev = 1.;
    EXPECT_THROW(validate_imom_root(identity, ground, ground, Spin::beta, 0, 1, result), std::runtime_error);
    const double x = std::sqrt(0.5);
    const RealMatrix rotated = {{x, x}, {x, -x}};
    const SlaterDeterminant tied{identity, energies, first, 1, rotated, energies, first, 1};
    EXPECT_THROW(validate_imom_root(identity, ground, tied, Spin::beta, 0, 1, result), std::runtime_error);
}

TEST_F(UksImomRoot, ValidateImomRootRejectsInvalidGapOrProjection)
{
    for (double gap : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        result.delta_e_ev = gap;
        EXPECT_THROW(validate_imom_root(identity, ground, excited, Spin::beta, 0, 1, result), std::runtime_error);
    }
    result.delta_e_ev = 1.;
    RealMatrix invalid = identity;
    invalid(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(validate_imom_root(invalid, ground, excited, Spin::beta, 0, 1, result), std::runtime_error);
}
} // namespace
