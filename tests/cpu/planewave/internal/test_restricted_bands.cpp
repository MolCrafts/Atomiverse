/// @file tests/cpu/planewave/internal/test_restricted_bands.cpp
/// @brief Unit tests of `RestrictedBands`
///        (cpu/planewave/internal/restricted_bands.h).
#include "atomiverse/cpu/planewave/internal/restricted_bands.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

using ATV::AccReal;
using ATV::cpu::pw::internal::RestrictedBands;
using ATV::electronic::Smearing;

namespace {
// Two k-points, three bands each; four electrons fill the lowest two bands
// up to Fermi–Dirac tails of width 0.01 Ha.
constexpr std::array<AccReal, 2> kWeights{0.25, 0.75};
constexpr AccReal kWidth = 0.01;

RestrictedBands filled_bands() {
    RestrictedBands bands(2);
    const std::array<AccReal, 4> first{-0.4, -0.1, 0.3, 0.9};
    const std::array<AccReal, 3> second{-0.35, -0.05, 0.25};
    bands.store(0, first, 3);
    bands.store(1, second, 3);
    bands.fill(kWeights, 4, kWidth, Smearing::fermi_dirac, 1);
    return bands;
}
} // namespace

TEST(RestrictedBands, ConstructorStartsEveryPointEmpty) {
    const RestrictedBands bands(3);
    for (std::size_t point = 0; point < 3; ++point)
        EXPECT_TRUE(bands.energies(point).empty());
    EXPECT_THROW(bands.energies(3), std::out_of_range);
}

TEST(RestrictedBands, StoreKeepsOnlyTheLowestRequestedBands) {
    RestrictedBands bands(1);
    const std::array<AccReal, 3> eigenvalues{-1, 0.5, 2};
    bands.store(0, eigenvalues, 2);
    ASSERT_EQ(bands.energies(0).size(), 2u);
    EXPECT_EQ(bands.energies(0)[0], -1);
    EXPECT_EQ(bands.energies(0)[1], 0.5);
    EXPECT_THROW(bands.store(0, eigenvalues, -1), std::invalid_argument);
}

TEST(RestrictedBands, RefineMuRejectsInvalidWeightsAndWidth) {
    constexpr std::array<AccReal, 1> values{1};
    EXPECT_THROW(RestrictedBands::refine_mu(values, {}, 1, 1, 0),
                 std::invalid_argument);
    EXPECT_THROW(RestrictedBands::refine_mu(values, values, 1, 0, 0),
                 std::invalid_argument);
}

TEST(RestrictedBands, RefineMuRemovesPopulationErrorAndPreservesGapPlateau) {
    constexpr std::array<AccReal, 2> energies{-1, 1};
    constexpr std::array<AccReal, 2> weights{1, 1};
    EXPECT_NEAR(RestrictedBands::refine_mu(energies, weights, 2, 1, 1e-10), 0.,
                1e-15);
    EXPECT_EQ(RestrictedBands::refine_mu(energies, weights, 2, .001, .25), .25);
}

TEST(RestrictedBands, FillConservesElectronsAndWeightsBandEnergyOnce) {
    const auto bands = filled_bands();
    AccReal electrons = 0, band_energy = 0;
    for (std::size_t point = 0; point < 2; ++point) {
        const auto occupation = bands.occupation_row(point);
        const auto energy = bands.energies(point);
        ASSERT_EQ(occupation.size(), energy.size());
        for (std::size_t band = 0; band < energy.size(); ++band) {
            EXPECT_GE(occupation[band], 0);
            EXPECT_LE(occupation[band], 2);
            electrons += kWeights[point] * occupation[band];
            band_energy += kWeights[point] * occupation[band] * energy[band];
        }
    }
    EXPECT_NEAR(electrons, 4, 1e-10);
    EXPECT_NEAR(bands.band_energy_ha(), band_energy, 1e-14);
    EXPECT_EQ(bands.occupations().size(), 6u);
    RestrictedBands mismatched(2);
    EXPECT_THROW(mismatched.fill(std::array<AccReal, 1>{1}, 4, kWidth,
                                 Smearing::fermi_dirac, 1),
                 std::invalid_argument);
}

TEST(RestrictedBands, OccupationRowRequiresFill) {
    RestrictedBands bands(1);
    const std::array<AccReal, 2> eigenvalues{-1, 1};
    bands.store(0, eigenvalues, 2);
    EXPECT_THROW(bands.occupation_row(0), std::logic_error);
}

TEST(RestrictedBands, PublishAddsSmearingTermAndConvertsToRydberg) {
    const auto bands = filled_bands();
    ATV::cpu::pw::PWResult result;
    constexpr AccReal ks = -7.25;
    bands.publish(result, ks);
    namespace qe = ATV::cpu::pw::rounded_units;
    // −TS is nonpositive for Fermi–Dirac and is added to the KS energy.
    EXPECT_LE(result.e_entropy, 0);
    EXPECT_NEAR(result.energy_ha,
                ks + result.e_entropy * qe::rydberg_to_hartree, 1e-14);
    EXPECT_NEAR(result.energy, result.energy_ha / qe::rydberg_to_hartree,
                1e-14);
    EXPECT_NEAR(result.n_elec_occ, 4, 1e-10);
    // The gap between band 2 (-0.05 Ha) and band 3 (0.25 Ha) holds μ.
    const double mu_ha = result.e_fermi * qe::rydberg_to_hartree;
    EXPECT_GT(mu_ha, -0.05);
    EXPECT_LT(mu_ha, 0.25);
}
