#include "atomiverse/core/path/internal/compensated_sum.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "support/reference.h"
#include <array>
#include <gtest/gtest.h>
#include <limits>
#include <numeric>
#include <span>

using ATV::cpu::semiempirical::internal::Gfn1Filling;

TEST(Gfn1Filling, ConstructorRejectsInvalidTemperatureAndCapacity)
{
    EXPECT_THROW(Gfn1Filling(2, 1, -1), std::invalid_argument);
    EXPECT_THROW(Gfn1Filling(2, 1, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_THROW(Gfn1Filling(2, 3, 300), std::invalid_argument);
    EXPECT_THROW(Gfn1Filling(2, -1, 300), std::invalid_argument);
    EXPECT_THROW(Gfn1Filling(2, 1, 0, -1), std::invalid_argument);
    EXPECT_THROW(Gfn1Filling(2, 1, 0, std::numeric_limits<int>::max()), std::invalid_argument);
}

TEST(Gfn1Filling, ResetCountsReusesThermalStorageAndClearsEntropy)
{
    Gfn1Filling f(2, 1, Gfn1Filling::HartreeWidth{0.001});
    const auto* data = f.occupations().data();
    f.fill({0., 0.});
    EXPECT_NEAR(f.entropy(), 4 * std::log(2.), 1e-13);
    f.reset_counts(0, 1);
    EXPECT_EQ(f.entropy(), 0.);
    f.fill({0., 0.});
    // One alpha electron equally distributed on two degenerate levels.
    EXPECT_NEAR(f.entropy(), 2 * std::log(2.), 1e-13);
    EXPECT_EQ(f.occupations(), (std::vector<double>{0.5, 0.5}));
    f.reset_counts(0, 0);
    EXPECT_EQ(f.active_columns(), 0);
    EXPECT_EQ(f.ts_eh(), 0.);
    EXPECT_EQ(data, f.occupations().data());
}

TEST(Gfn1Filling, ResetCountsRestoresIntegerFillingAndRejectsOverflow)
{
    Gfn1Filling f(3, 3, 0);
    f.reset_counts(1, 1);
    EXPECT_THROW(f.reset_counts(2, 2), std::invalid_argument);
    f.fill({-1., 0., 1.});
    EXPECT_EQ(f.occupations(), (std::vector<double>{2., 1., 0.}));
    EXPECT_EQ(f.ts_eh(), 0.);
}

TEST(Gfn1Filling, FillRejectsInvalidSpectrumEvenForIntegerPairs)
{
    Gfn1Filling f(2, 1, 0);
    EXPECT_THROW(f.fill({0.}), std::invalid_argument);
    EXPECT_THROW(f.fill({1., 0.}), std::invalid_argument);
    EXPECT_THROW(f.fill({0., std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
}

TEST(Gfn1Filling, FillConservesCountAcrossDegenerateAndSplitSpectra)
{
    // An explicit positive width bypasses the GFN1 kelvin cutoff.
    Gfn1Filling tiny(2, 1, Gfn1Filling::HartreeWidth{1e-8});
    tiny.fill({0., 0.});
    EXPECT_EQ(tiny.occupations()[0], 1.);
    EXPECT_EQ(tiny.occupations()[1], 1.);
    EXPECT_NEAR(tiny.ts_eh(), 4e-8 * std::log(2.), 1e-20);
    // Four electrons share three degenerate p orbitals just above 0.1 K.
    Gfn1Filling oxygen(4, 3, 0.1001);
    oxygen.fill({-2., -1.5, -1.5, -1.5});
    EXPECT_EQ(oxygen.occupations()[0], 2.);
    for (int i = 1; i < 4; ++i)
        EXPECT_NEAR(oxygen.occupations()[i], 4. / 3., 1e-13);
    EXPECT_NEAR(std::accumulate(oxygen.occupations().begin(), oxygen.occupations().end(), 0.), 6., 1e-13);

    Gfn1Filling f(2, 1, 10000);
    f.fill({0., 0.});
    EXPECT_NEAR(f.occupations()[0], 1, 1e-13);
    EXPECT_NEAR(f.occupations()[1], 1, 1e-13);
    EXPECT_NEAR(f.entropy(), 4 * std::log(2.), 1e-13);
    EXPECT_GT(f.ts_eh(), 0);
    f.fill({-0.01, 0.04});
    EXPECT_GT(f.occupations()[0], 1);
    EXPECT_LT(f.occupations()[0], 2);
    EXPECT_NEAR(f.occupations()[0] + f.occupations()[1], 2, 1e-13);
    // The absolute count is too large to resolve 1e-13 by subtraction.
    Gfn1Filling large(864, 320, 300);
    auto levels = ATV::cpu::linalg::RealVector::from_shape({864});
    levels.fill(-1.);
    large.fill(levels);
    // A plain sum of 864 values has rounding errors above the tolerance.
    ATV::path::internal::CompensatedSum excess{};
    for (const double n : large.occupations())
        excess += n;
    excess += -640.;
    EXPECT_NEAR(excess.high, 0., 1e-13);
    Gfn1Filling uneven(4, 1, 10000);
    uneven.fill({-0.12, -0.08, 0.01, 0.05});
    EXPECT_NEAR(std::accumulate(uneven.occupations().begin(), uneven.occupations().end(), 0.), 2, 1e-13);
}

// DFTB+ 26.1 (parser 12), neutral mio-1-1 clusters with atomic SCC, 1e-11 e,
// 300 cycles, Broyden 0.2. Geometries, integrals and units from
// DFTB2.CalcForcesWithOnsiteCorrection in test_dftb2_onsite.cpp.
// Fermi 20000 K (kT = 0.06333623126911224 Ha). Water then acrolein, off then on.
// results.tag Mermin F, U = 2*extrapolated0_energy - F [eV], detailed.out TS/kT,
// filling [e] checked against band.out, gross charges [e], xyz forces [eV/Å],
// eigenvalues [Ha]. Tightening SCC to 1e-12 e changed forces by <2e-11 eV/Å.
TEST(Gfn1Filling, FillRestrictedOnsiteSpectra)
{
    using namespace ATV::units;
    atv_test::Reference pins("dftb2_onsite_fermi");
    const auto check = [&]<std::size_t Levels, std::size_t Atoms>(int pairs) {
        Gfn1Filling filling(Levels, pairs, Gfn1Filling::HartreeWidth{20000 * kB_ev_per_k / kHartreeInEv});
        for (int state = 0; state < 2; ++state)
        {
            double free_energy{};
            double internal_energy{};
            double entropy{};
            std::array<double, Levels> occupations{};
            std::array<double, Atoms> charges{};
            std::array<std::array<double, 3>, Atoms> forces{};
            auto levels = ATV::cpu::linalg::RealVector::from_shape({Levels});
            std::span spectrum(levels.data(), levels.size());
            pins(free_energy, internal_energy, entropy, occupations, charges, forces, spectrum);
            filling.fill(levels);
            const auto& f = filling.occupations();
            EXPECT_NEAR(std::accumulate(f.begin(), f.end(), 0.), 2 * pairs, 1e-10);
            EXPECT_GT(f[pairs], 1e-4);
            for (std::size_t i = 0; i < Levels; ++i)
                EXPECT_NEAR(f[i], occupations[i], 1e-5);
            EXPECT_NEAR(filling.entropy(), entropy, 1e-5);
            EXPECT_NEAR(filling.ts_eh() * kHartreeInEv, internal_energy - free_energy, 1e-5);
        }
    };
    check.operator()<6, 3>(4);
    check.operator()<20, 8>(11);
}

TEST(Gfn1Filling, FillKeepsIntegerLimitsEntropyFree)
{
    for (int pairs = 0; pairs <= 2; ++pairs)
    {
        Gfn1Filling f(2, pairs, pairs == 1 ? 0.1 : 20000);
        f.fill({0., 0.});
        EXPECT_EQ(f.occupations()[0], pairs > 0 ? 2 : 0);
        EXPECT_EQ(f.occupations()[1], pairs == 2 ? 2 : 0);
        EXPECT_EQ(f.ts_eh(), 0);
    }
}

TEST(Gfn1Filling, DensityUsesSignedFractionalWeights)
{
    Gfn1Filling f(2, 1, 10000);
    const double e = ATV::units::kB_ev_per_k * 10000 * ATV::units::kEvInHartree * std::log(3.);
    f.fill({-e, e});
    ATV::cpu::linalg::RealMatrix C = {{0.6, 0.8}, {0.8, -0.6}};
    ATV::cpu::linalg::RealMatrix P;
    ATV::cpu::linalg::RealMatrix W;
    f.density(C, P, false);
    f.density(C, W, true);
    EXPECT_EQ(P(1, 0), P(0, 1));
    EXPECT_NEAR(P(0, 0), 0.86, 1e-13);
    EXPECT_NEAR(P(0, 1), 0.48, 1e-13);
    EXPECT_NEAR(W(0, 1), -0.96 * e, 1e-13);
    EXPECT_NEAR(W(0, 0), -0.22 * e, 1e-13);
}

TEST(Gfn1Filling, DensityOverwritesBothTrianglesWithNoOccupiedColumns)
{
    Gfn1Filling empty(2, 0, 0);
    empty.fill({-1., 1.});
    ATV::cpu::linalg::RealMatrix C = {{1., 0.}, {0., 1.}};
    ATV::cpu::linalg::RealMatrix P = C;
    P.fill(3.);
    empty.density(C, P, false);
    for (double value : P)
        EXPECT_EQ(value, 0.);
}

TEST(Gfn1Filling, DensityWeightsSinglesInBothContractions)
{
    Gfn1Filling f(3, 1, 0.1, 1);
    f.fill({-1., 0.5, 1.});
    EXPECT_EQ(f.active_columns(), 2);
    EXPECT_EQ(f.entropy(), 0.);
    ATV::cpu::linalg::RealMatrix C = {{0.6, 0.8, 0.}, {0.8, -0.6, 0.}, {0., 0., 1.}};
    ATV::cpu::linalg::RealMatrix P;
    ATV::cpu::linalg::RealMatrix W;
    f.density(C, P, false);
    f.density(C, W, true);
    EXPECT_NEAR(P(0, 0), 1.36, 1e-14);
    EXPECT_NEAR(P(0, 1), 0.48, 1e-14);
    EXPECT_NEAR(W(0, 0), -0.40, 1e-14);
    EXPECT_NEAR(W(0, 1), -1.20, 1e-14);
    EXPECT_EQ(W(2, 2), 0.);
}

TEST(Gfn1Filling, FillConservesSeparateSpinsAcrossRepeatedSpectra)
{
    for (int beta : {0, 1})
    {
        Gfn1Filling f(2, beta, 300, 1);
        f.fill({-1., 1.});
        EXPECT_EQ(f.entropy(), 0.);
        for (int i = 0; i < 2; ++i)
        {
            f.fill({0., 0.});
            EXPECT_EQ(f.occupations()[0], beta + 0.5);
            EXPECT_EQ(f.occupations()[1], beta + 0.5);
            EXPECT_NEAR(f.entropy(), 2 * std::log(2.), 1e-14);
        }
    }
}

TEST(Gfn1Filling, DensityMatchesFullGramAcrossPanelBoundary)
{
    constexpr int n = 135;
    Gfn1Filling f(n, 1, 0., 1);
    ATV::cpu::linalg::RealVector levels;
    levels.resize({n});
    std::iota(levels.begin(), levels.end(), 0.);
    f.fill(levels);
    ATV::cpu::linalg::RealMatrix C;
    ATV::cpu::linalg::RealMatrix full;
    ATV::cpu::linalg::RealMatrix band;
    C.resize({n, n});
    C.fill(0.);
    for (int i = 0; i < n; ++i)
    {
        C(i, 0) = i * 0.001;
        C(i, 1) = 1. - C(i, 0);
    }
    f.density(C, full, false);
    f.density(C, band, false, 4);
    for (int j = 0; j < n; ++j)
    {
        for (int i = std::max(0, j - 4); i < std::min(n, j + 5); ++i)
            EXPECT_NEAR(full(i, j), band(i, j), 1e-14);
    }
}
