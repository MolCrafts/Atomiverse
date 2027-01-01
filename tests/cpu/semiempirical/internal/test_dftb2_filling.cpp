/// @file cpu/semiempirical/internal/test_dftb2_filling.cpp
#include "atomiverse/cpu/semiempirical/internal/dftb2_filling.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

namespace
{
using ATV::cpu::semiempirical::internal::Dftb2Filling;

TEST(Dftb2Filling, FillSharesChemicalPotentialAcrossUnequalWeights)
{
    // At width 1 eV and mu=0 the two spectra give n=(3/2,1) and (1/2,1/2).
    // Their weighted count is 2, though neither point contains 2 electrons.
    const double gap = std::log(3.);
    Dftb2Filling fill({.mesh = {3, 1, 1}}, 2, 1.);
    fill.set_spectrum(0, std::array{-gap, 0.});
    fill.set_spectrum(1, std::array{gap, gap});
    const auto mu = fill.fill(1);
    ASSERT_TRUE(mu.has_value());
    EXPECT_NEAR(*mu, 0., 1e-12);
    const std::array expected{1.5, 1., .5, .5};
    for (std::size_t i = 0; i < expected.size(); ++i)
        EXPECT_NEAR(fill.occupations()[i], expected[i], 1e-12);
    EXPECT_NEAR(fill.electron_count(), 2., 1e-12);
    EXPECT_NEAR(fill.band_energy(), -2. * gap / 3., 1e-12);
    const double s = -2 * (.25 * std::log(.25) + .75 * std::log(.75));
    EXPECT_NEAR(fill.entropy(), (4. * s + 4. * std::log(2.)) / 3., 1e-12);
}

TEST(Dftb2Filling, FillSharesDegenerateFrontierAcrossFoldedPointsAtZeroTemperature)
{
    // Unfolded levels in eV: -2, -2, 0, 0, 0, 2. The third pair occupies
    // all three zero-energy states equally, including the Gamma state.
    Dftb2Filling fill({.mesh = {3, 1, 1}}, 2, 0.);
    fill.set_spectrum(0, std::array{-2., 0.});
    fill.set_spectrum(1, std::array{0., 2.});
    EXPECT_FALSE(fill.fill(1));
    const std::array expected{2., 2. / 3., 2. / 3., 0.};
    for (std::size_t i = 0; i < expected.size(); ++i)
        EXPECT_DOUBLE_EQ(fill.occupations()[i], expected[i]);
    EXPECT_DOUBLE_EQ(fill.electron_count(), 2.);
    EXPECT_DOUBLE_EQ(fill.band_energy(), -8. / 3.);
    EXPECT_EQ(fill.active_columns(0), 2);
    EXPECT_EQ(fill.active_columns(1), 1);
}

TEST(Dftb2Filling, FillHandlesDegenerateGammaAndSaturation)
{
    Dftb2Filling fill({}, 2, .2);
    fill.set_spectrum(0, std::array{-1., -1.});
    for (int pairs : {1, 0, 2})
    {
        const auto mu = fill.fill(pairs);
        EXPECT_EQ(mu.has_value(), pairs == 1);
        EXPECT_EQ(fill.active_columns(0), pairs == 0 ? 0 : 2);
        EXPECT_DOUBLE_EQ(fill.electron_count(), 2. * pairs);
        EXPECT_DOUBLE_EQ(fill.entropy(), pairs == 1 ? 4 * std::log(2.) : 0.);
        for (double n : fill.occupations())
            EXPECT_DOUBLE_EQ(n, pairs);
    }
}

TEST(Dftb2Filling, FillPreservesAnInsulatingGapOnADenseMesh)
{
    // At mu = 0 eV both tails are below 2e-21 electrons per band.
    // The multiplicities of the folded points must sum to 25^3.
    Dftb2Filling fill({.mesh = {25, 25, 25}}, 33, 1.);
    std::array<double, 33> levels;
    levels.fill(-50.);
    levels.back() = 50.;
    for (std::size_t k = 0; k < fill.points().size(); ++k)
        fill.set_spectrum(k, levels);
    ASSERT_TRUE(fill.fill(32));
    EXPECT_NEAR(fill.electron_count(), 64., 1e-13);
    EXPECT_NEAR(fill.entropy(), 0., 1e-13);
}

TEST(Dftb2Filling, FillResolvesColdDegenerateFrontier)
{
    // Two electrons in three equivalent orbitals, per-spin probability 1/3.
    // Rounding mu to an absolute energy in eV loses the shift -kT ln(2).
    Dftb2Filling fill({}, 4, 0.01 * ATV::units::kB_ev_per_k);
    fill.set_spectrum(0, std::array{-15., -8., -8., -8.});
    ASSERT_TRUE(fill.fill(2));
    EXPECT_NEAR(fill.electron_count(), 4., 1e-13);
    for (int i = 1; i < 4; ++i)
        EXPECT_NEAR(fill.occupations()[i], 2. / 3., 1e-13);
    EXPECT_NEAR(fill.entropy(), 6. * std::log(3.) - 4. * std::log(2.), 1e-13);
}

TEST(Dftb2Filling, FillAcceptsHalfPairsOnlyAtPositiveWidth)
{
    Dftb2Filling hot({}, 1, .1);
    hot.set_spectrum(0, std::array{-1.});
    ASSERT_TRUE(hot.fill(.5));
    EXPECT_NEAR(hot.electron_count(), 1., 1e-12);
    EXPECT_NEAR(hot.column_scales(0)[0], std::sqrt(.5), 1e-12);
    EXPECT_THROW(hot.fill(.25), std::invalid_argument);
    EXPECT_THROW(hot.fill(1.5), std::invalid_argument);
    EXPECT_THROW(hot.fill(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    Dftb2Filling cold({}, 1, 0.);
    EXPECT_THROW(cold.fill(.5), std::invalid_argument);
}

TEST(Dftb2Filling, FillRejectsExcessElectronsAndNonfiniteSpectrum)
{
    Dftb2Filling fill({}, 2, 1.);
    fill.set_spectrum(0, std::array{-1., 1.});
    EXPECT_THROW(fill.fill(3), std::invalid_argument);
    fill.set_spectrum(0, std::array{0., std::numeric_limits<double>::infinity()});
    EXPECT_THROW(fill.fill(1), std::invalid_argument);
    EXPECT_THROW(fill.fill(2), std::invalid_argument);
}
} // namespace
