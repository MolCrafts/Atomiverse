/// @file tests/cpu/semiempirical/internal/test_nddo_system.cpp
/// @brief Valence occupations and the charged AM1 starting density.
#include "atomiverse/cpu/semiempirical/internal/nddo_system.h"

#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

using namespace ATV;
using namespace ATV::cpu::semiempirical;

TEST(NDDOSystem, ConstructorRejectsEmptyOddAndOverfullSinglets)
{
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 1;
    for (int charge : {2, 1, -3, -4, std::numeric_limits<int>::min()})
    {
        SCOPED_TRACE(charge);
        EXPECT_THROW((NDDOSystem{frame, charge, 1}), std::runtime_error);
    }
    const NDDOSystem full{frame, -2, 1};
    EXPECT_EQ(full.n_alpha, 2);
    EXPECT_EQ(full.n_beta, 2);
}

TEST(NddoSystem, InitialDiagonalDensityGuessDistributesChargeOverAllOrbitals)
{
    cpu::Frame frame(5);
    auto z = frame.span(kAtom_atomic_number);
    z[0] = 7;
    z[1] = z[2] = z[3] = z[4] = 1;
    const NDDOSystem ammonium{frame, 1, 1};
    const auto diagonal = initial_diagonal_density_guess(ammonium);
    ASSERT_EQ(diagonal.size(), 8u);
    for (std::size_t i = 0; i < diagonal.size(); ++i)
        EXPECT_NEAR(diagonal[i], i < 4 ? 1.125 : 0.875, 2e-12);
}
