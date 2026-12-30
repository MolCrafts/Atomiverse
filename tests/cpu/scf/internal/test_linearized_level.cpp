#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/linearized_level.h"

namespace
{
using namespace ATV::cpu::scf;
using internal::linearized_level;

// One mode on the occupied side, d = -1 - (-0.5) + 0.5 = 0 Ha.
// Re Σ = 0 and Re Σ' = coupling² / η² at the pole.
constexpr double eta = 1e-8;
const RealVector energies{-1.0, -0.5};
const RealVector mode{0.5};

TEST(LinearizedLevel, GivesPositiveDerivativeAtPole)
{
    const RealMatrix coupling{{0.0}, {eta / 2}};
    const auto [energy, z] = linearized_level(0, 2, energies, mode, coupling);
    EXPECT_DOUBLE_EQ(energy, -1.0);
    EXPECT_DOUBLE_EQ(z, 4.0 / 3.0);
}

TEST(LinearizedLevel, RejectsSingularDenominatorAtPole)
{
    const RealMatrix coupling{{0.0}, {eta}};
    EXPECT_THROW(linearized_level(0, 2, energies, mode, coupling), std::runtime_error);
}

TEST(LinearizedLevel, RejectsNonfiniteCoupling)
{
    const RealMatrix coupling{{0.0}, {std::numeric_limits<double>::quiet_NaN()}};
    EXPECT_THROW(linearized_level(0, 2, energies, mode, coupling), std::runtime_error);
}
} // namespace
