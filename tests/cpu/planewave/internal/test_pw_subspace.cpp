/// @file tests/cpu/planewave/internal/test_pw_subspace.cpp
/// @brief Unit tests of cpu/planewave/internal/pw_subspace.h.
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"

#include "cpu/planewave/internal/pw_test_helpers.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>

using namespace ATV::cpu::pw::internal;

TEST(PwSubspace, ComputeYlmGivesNormalizedCubicHarmonicsThroughF)
{
    // Explicit Y_3m(q̂) in the m = −3..3 order (no Condon–Shortley sign).
    constexpr double pi = atv_test::planewave::kPi;
    const double x = .3;
    const double y = -.4;
    const double z = 1.2;
    const double r = std::sqrt(x * x + y * y + z * z);
    const double u = x / r;
    const double v = y / r;
    const double w = z / r;
    const std::array<double, 7> want{
        std::sqrt(35 / (32 * pi)) * v * (3 * u * u - v * v), std::sqrt(105 / (4 * pi)) * u * v * w,
        std::sqrt(21 / (32 * pi)) * v * (5 * w * w - 1),     std::sqrt(7 / (16 * pi)) * w * (5 * w * w - 3),
        std::sqrt(21 / (32 * pi)) * u * (5 * w * w - 1),     std::sqrt(105 / (16 * pi)) * w * (u * u - v * v),
        std::sqrt(35 / (32 * pi)) * u * (u * u - 3 * v * v)};
    std::array<double, 7> got{};
    compute_ylm(x, y, z, r, 3, got.data());
    for (int m = 0; m < 7; ++m)
        EXPECT_NEAR(got[m], want[m], 1e-15) << "m=" << m;
    EXPECT_THROW(compute_ylm(x, y, z, r, 4, got.data()), std::invalid_argument);
}

TEST(PwSubspace, InitSubspaceCompletesKineticPairsAcrossSeedCutoff)
{
    GVectorList modes{};
    modes.g.resize(5);
    modes.ekin = {0, 1, 1, 2, 2};
    constexpr std::array partner{0, 2, 1, 4, 3};
    std::vector<std::complex<ATV::AccReal>> seeds;
    ASSERT_EQ(init_subspace(modes, {}, {}, {}, 1, seeds, nullptr, partner), 5);
    for (int j = 0; j < 5; ++j)
    {
        for (int i = 0; i < 5; ++i)
            EXPECT_EQ(seeds[5 * j + i], std::conj(seeds[5 * j + partner[i]]));
        for (int k = 0; k <= j; ++k)
        {
            std::complex<ATV::AccReal> dot{};
            for (int i = 0; i < 5; ++i)
                dot += std::conj(seeds[5 * j + i]) * seeds[5 * k + i];
            EXPECT_NEAR(std::abs(dot - double(j == k)), 0, 1e-14);
        }
    }
}

TEST(PwSubspace, InitSubspaceCompletesReflectedKineticPairs)
{
    GVectorList modes{};
    modes.g.resize(7);
    modes.ekin = {0, 1, 1, 2, 2, 3, 3};
    const std::array partner{0, 2, 1, 4, 3, 6, 5};
    using Complex = std::complex<ATV::AccReal>;
    std::vector<Complex> basis;
    // Four lowest modes split the second pair. Both directions must survive.
    ASSERT_EQ(init_subspace(modes, {}, {}, {}, 1, basis, nullptr, partner), 5);
    for (int a = 0; a < 5; ++a)
    {
        const auto* v = basis.data() + 7 * static_cast<std::ptrdiff_t>(a);
        for (int i = 0; i < 7; ++i)
            EXPECT_EQ(v[i], std::conj(v[partner[i]]));
        for (int b = 0; b < 5; ++b)
        {
            Complex overlap{};
            for (int i = 0; i < 7; ++i)
                overlap += std::conj(v[i]) * basis[7 * b + i];
            EXPECT_LT(std::abs(overlap - Complex(a == b)), 1e-14);
        }
    }
}

TEST(PwSubspace, InitSubspacePadsKineticSphereBySurfaceArea)
{
    GVectorList modes{};
    modes.g.resize(32);
    for (int i = 0; i < 32; ++i)
        modes.ekin.push_back(31 - i);
    std::vector<std::complex<ATV::AccReal>> basis;
    std::vector<std::complex<ATV::AccReal>> seeds;
    // Eight roots plus three shells of four directions each.
    ASSERT_EQ(init_subspace(modes, {}, {}, {}, 8, basis, &seeds), 20);
    ASSERT_EQ(seeds.size(), 20 * 32);
    for (int b = 0; b < 20; ++b)
        EXPECT_EQ(seeds[b * 32 + 31 - b], std::complex<ATV::AccReal>(1));
}

TEST(PwSubspace, OrthonormalizeRecoversSmallDirectionAlongsideIndependentColumn)
{
    // The first new column is e3. Removing q=(3,4,0)/5 from the last
    // leaves only 1e-9 times its orthogonal companion (-4,3,0)/5.
    using Complex = std::complex<ATV::AccReal>;
    std::vector<double> overlaps;
    for (bool reflected : {false, true})
    {
        const Complex phase = reflected ? Complex{1, 0} : Complex{0, 1};
        std::vector<Complex> basis{.6, .8, 0, 0, 0, 1, phase * (.6 - 8e-10), phase * (.8 + 6e-10), 0};
        ASSERT_EQ(orthonormalize(basis, 3, 1, 3, overlaps, reflected, 1e-24), 3);
        EXPECT_NEAR(std::abs(basis[6] + .8 * phase), 0, 1e-14);
        EXPECT_NEAR(std::abs(basis[7] - .6 * phase), 0, 1e-14);
        EXPECT_EQ(basis[8], Complex{});
    }
}

TEST(PwSubspace, OrthonormalizePreservesOrderedDirectionsAfterPrefixProjection)
{
    using Complex = std::complex<ATV::AccReal>;
    const Complex i{0, 1};
    for (bool reflected : {false, true})
    {
        // An upper triangular combination of e0, (0,i,-i)/√2 and
        // (0,1,1)/√2 has that ordered QR basis for positive diagonal.
        const auto a = reflected ? Complex{1} : i;
        std::vector<Complex> basis{1, 0, 0, 2, i, -i, -1, 1. + a * i, 1. - a * i};
        std::vector<double> scratch;
        scratch.reserve(16);
        ASSERT_EQ(orthonormalize(basis, 3, 1, 3, scratch, reflected), 3);
        const double u = std::sqrt(.5);
        const std::array<Complex, 9> expected{1, 0, 0, 0, i * u, -i * u, 0, u, u};
        for (std::size_t j = 0; j < expected.size(); ++j)
            EXPECT_NEAR(std::abs(basis[j] - expected[j]), 0, 1e-14);
    }
}

TEST(PwSubspace, OrthonormalizeRetainsDirectionBelowGramResolution)
{
    // The squared 1e-10 component rounds away in the Gram matrix, but
    // direct projection resolves it above the 1e-12 norm cutoff.
    std::vector<std::complex<ATV::AccReal>> basis{1, 0, 1, 1e-10};
    std::vector<double> scratch;
    scratch.reserve(16);
    ASSERT_EQ(orthonormalize(basis, 2, 0, 2, scratch, false, 1e-24), 2);
    EXPECT_NEAR(std::abs(basis[2]), 0, 1e-14);
    EXPECT_NEAR(std::abs(basis[3] - 1.), 0, 1e-14);
}

TEST(PwSubspace, OrthonormalizeCompactsDependentColumnsAcrossPanels)
{
    using Complex = std::complex<ATV::AccReal>;
    const Complex i{0, 1};
    std::vector<double> overlaps(12);
    const auto* storage = overlaps.data();
    for (bool reflected : {false, true})
    {
        // Reflection exchanges modes 1 and 2. Columns 2 and 4 lie in
        // the span of earlier columns, including the retained prefix.
        std::vector<Complex> basis{1, 0, 0, 2, i, -i, 3, 2. * i, -2. * i, 1, 1. + i, 1. - i, 0, 1, 1};
        if (!reflected)
        {
            for (int j = 3; j < 15; ++j)
                basis[j] *= i;
        }
        std::vector<int> dropped;
        ASSERT_EQ(orthonormalize(basis, 3, 1, 5, overlaps, reflected, 1e-24, &dropped), 3);
        EXPECT_EQ(storage, overlaps.data());
        EXPECT_EQ(dropped, (std::vector<int>{2, 4}));
        for (int a = 0; a < 3; ++a)
        {
            for (int b = 0; b < 3; ++b)
            {
                Complex dot{};
                for (int k = 0; k < 3; ++k)
                    dot += std::conj(basis[3 * a + k]) * basis[3 * b + k];
                EXPECT_NEAR(std::abs(dot - double(a == b)), 0, 1e-14);
            }
        }
    }
}

TEST(PwSubspace, OrthonormalizeEmptyPanelPreservesCachedProjection)
{
    std::vector<std::complex<ATV::AccReal>> basis;
    std::vector<std::complex<ATV::AccReal>> projected{2.};
    std::vector<double> scratch;
    EXPECT_EQ(orthonormalize(basis, 1, 0, 0, scratch, false, 1e-12, nullptr, {}, projected), 0);
    EXPECT_DOUBLE_EQ(projected[0].real(), 2.);
}

TEST(PwSubspace, OrthonormalizeRecoversDirectionAfterLateCancellation)
{
    using Complex = std::complex<ATV::AccReal>;
    // q = (3,4,0)/5. Both new columns project to (-4,3,0)/5
    // except for a tiny independent imaginary component of the last one.
    // After removing the second direction only i e_z can remain.
    std::vector<Complex> basis{.6, .8, 0, -.65, .8, 0, -.65, .8, Complex{0, 1e-9}};
    std::vector<double> overlaps;
    ASSERT_EQ(orthonormalize(basis, 3, 1, 3, overlaps, false, 1e-24), 3);
    EXPECT_NEAR(std::abs(basis[6]), 0, 1e-14);
    EXPECT_NEAR(std::abs(basis[7]), 0, 1e-14);
    EXPECT_NEAR(std::abs(basis[8] - Complex(0, 1)), 0, 1e-14);
}

TEST(PwSubspace, OrthonormalizeRemovesComplexUpperTriangleAfterPrefixProjection)
{
    using Complex = std::complex<ATV::AccReal>;
    const Complex i{0, 1};
    // The two projected columns are 2 e₂ and i e₂ + 3i e₃.
    // Positive diagonal QR leaves e₂ and i e₃.
    std::vector<Complex> basis{1, 0, 0, 0, 0, 1, 0, 0, i, 1, 2, 0, 1, 0, i, 3. * i};
    std::vector<double> overlaps(12);
    const auto* storage = overlaps.data();
    ASSERT_EQ(orthonormalize(basis, 4, 2, 4, overlaps), 4);
    EXPECT_EQ(storage, overlaps.data());
    const std::array<Complex, 16> expected{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, i};
    for (int j = 0; j < 16; ++j)
        EXPECT_LT(std::abs(basis[j] - expected[j]), 1e-14);
}

TEST(PwSubspace, OrthonormalizeRecoversSmallDirectionInProjectedPanel)
{
    using Complex = std::complex<ATV::AccReal>;
    // Reflection swaps the last two rows. The last column differs from
    // its predecessor by a sine mode below Gram-matrix resolution.
    const Complex i{0, 1};
    std::vector<Complex> basis{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1. + 1e-9 * i, 1. - 1e-9 * i};
    std::vector<double> overlaps;
    ASSERT_EQ(orthonormalize(basis, 4, 2, 4, overlaps, true, 1e-24), 4);
    EXPECT_LT(std::abs(basis[14] - i / std::sqrt(2.)), 1e-14);
    EXPECT_LT(std::abs(basis[15] + i / std::sqrt(2.)), 1e-14);
}
