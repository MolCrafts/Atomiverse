/// @file tests/cpu/planewave/internal/test_fft.cpp
/// @brief Unit tests of cpu/planewave/internal/fft.h: `FFTPlan3D`,
///        `PrunedFFT3D` and the Fourier index helpers.
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/planewave/internal/fft.h"
#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using ATV::cpu::device::FftBuffer;
using namespace ATV;
using namespace ATV::cpu::pw::internal;

TEST(FFTPlan3D, C2rConsumeTransformsDisposableSpectrumIntoOffsetOutput)
{
    FFTPlan3D plan(8, 6, 4);
    FftBuffer<fftw_complex> spectrum(plan.nc());
    FftBuffer<AccReal> samples(plan.nr() + 1);
    std::fill_n(samples.data(), plan.nr() + 1, 0.25);
    plan.r2c(samples.data(), spectrum.data());
    for (int point = 0; point < plan.nr(); ++point)
        EXPECT_EQ(samples.data()[point], 0.25);
    plan.c2r_consume(spectrum.data(), samples.data() + 1);
    EXPECT_EQ(samples.data()[0], 0.25);
    for (int point = 1; point <= plan.nr(); ++point)
        EXPECT_NEAR(samples.data()[point], 0.25 * plan.nr(), 1e-12);
}

TEST(FFTPlan3D, C2cFwdReusesPlanAcrossIndependentComplexGrids)
{
    FFTPlan3D plan(48, 40, 36);
    for (double amplitude : {1.0, -0.5})
    {
        FftBuffer<fftw_complex> grid(plan.nr());
        for (int point = 0; point < plan.nr(); ++point)
        {
            grid.data()[point][0] = 0;
            grid.data()[point][1] = point == 1 ? amplitude : 0;
        }
        plan.c2c_fwd(grid.data());
        EXPECT_NEAR(grid.data()[12][0], amplitude, 1e-12);
        EXPECT_NEAR(grid.data()[12][1], 0, 1e-12);
        plan.c2c_bwd(grid.data());
        EXPECT_NEAR(grid.data()[1][1] / plan.nr(), amplitude, 1e-12);
    }
}

TEST(FFTPlan3D, C2rInvertsR2cUpToGridSize)
{
    int nx = 12;
    int ny = 12;
    int nz = 12;
    FFTPlan3D plan(nx, ny, nz);
    int nr = nx * ny * nz;
    int nc = (nx / 2 + 1) * ny * nz;

    std::vector<AccReal> orig(nr);
    std::mt19937 rng(42);
    std::uniform_real_distribution<AccReal> dist(-1, 1);
    for (int i = 0; i < nr; ++i)
        orig[i] = dist(rng);

    auto* cbuf = fftw_alloc_complex(static_cast<size_t>(nc));
    std::vector<AccReal> back(nr);

    plan.r2c(orig.data(), cbuf);
    plan.c2r(cbuf, back.data());

    // FFTW c2r is unnormalized: back[i] = nr * orig[i]. Normalize for round-trip check.
    const AccReal norm = static_cast<AccReal>(1) / static_cast<AccReal>(nr);
    AccReal max_err = 0;
    for (int i = 0; i < nr; ++i)
        max_err = std::max(max_err, std::abs(back[i] * norm - orig[i]));
    fftw_free(cbuf);
    EXPECT_LT(static_cast<double>(max_err), 1e-10);
}

namespace
{
// Deterministic pseudo-random sample in [-1, 1].
double sample(int index, int salt) { return std::sin(0.37 * index + 1.3 * salt) * std::cos(0.11 * index * salt); }
bool in_window(int x, int y, int active_x, int active_y, int ny, bool mirror)
{
    return x < active_x && (y < active_y || (mirror && y >= ny - active_y));
}
} // namespace

TEST(Fft, FftIndexWrapsNegativeModes)
{
    EXPECT_EQ(fft_index(0, 8), 0);
    EXPECT_EQ(fft_index(3, 8), 3);
    EXPECT_EQ(fft_index(-1, 8), 7);
    EXPECT_EQ(fft_index(-9, 8), 7);
    EXPECT_EQ(fft_index(8, 8), 0);
}

TEST(Fft, HalfComplexIndexFoldsUpperXHalfToConjugatePartner)
{
    bool conj = true;
    // (1, -2, 3) on 8×6×5 lies in the stored half.
    EXPECT_EQ(half_complex_index(1, -2, 3, 8, 6, 5, conj), 1 + 5 * (4 + 6 * 3));
    EXPECT_FALSE(conj);
    // (-1, 2, -3) is its Hermitian partner: same slot, conjugated.
    EXPECT_EQ(half_complex_index(-1, 2, -3, 8, 6, 5, conj), 1 + 5 * (4 + 6 * 3));
    EXPECT_TRUE(conj);
}

TEST(PrunedFFT3D, ConstructorRejectsWindowOutsideGrid)
{
    using Layout = PrunedFFT3D::Layout;
    EXPECT_THROW(PrunedFFT3D(Layout::complex, 8, 6, 4, 9, 2, false), std::invalid_argument);
    EXPECT_THROW(PrunedFFT3D(Layout::half_complex, 8, 6, 4, 6, 2, true), std::invalid_argument);
    EXPECT_THROW(PrunedFFT3D(Layout::complex, 8, 6, 4, 2, 0, false), std::invalid_argument);
}

TEST(PrunedFFT3D, ForwardMatchesFullTransformInsideWindow)
{
    constexpr int nx = 8;
    constexpr int ny = 6;
    constexpr int nz = 5;
    constexpr int ax = 4;
    constexpr int ay = 3;
    FFTPlan3D full(nx, ny, nz);
    PrunedFFT3D pruned(PrunedFFT3D::Layout::complex, nx, ny, nz, ax, ay, false);
    FftBuffer<fftw_complex> a(full.nr());
    FftBuffer<fftw_complex> b(full.nr());
    for (int i = 0; i < full.nr(); ++i)
    {
        a.data()[i][0] = b.data()[i][0] = sample(i, 1);
        a.data()[i][1] = b.data()[i][1] = sample(i, 2);
    }
    full.c2c_fwd(a.data());
    pruned.forward(b.data());
    for (int z = 0; z < nz; ++z)
    {
        for (int y = 0; y < ny; ++y)
        {
            for (int x = 0; x < nx; ++x)
            {
                if (!in_window(x, y, ax, ay, ny, false))
                    continue;
                const int i = x + nx * (y + ny * z);
                EXPECT_NEAR(b.data()[i][0], a.data()[i][0], 1e-12) << i;
                EXPECT_NEAR(b.data()[i][1], a.data()[i][1], 1e-12) << i;
            }
        }
    }
    FftBuffer<AccReal> field(full.nr());
    EXPECT_THROW(pruned.r2c(field.data(), b.data()), std::invalid_argument);
}

TEST(PrunedFFT3D, BackwardMatchesFullTransformOfWindowedModes)
{
    constexpr int nx = 8;
    constexpr int ny = 6;
    constexpr int nz = 5;
    constexpr int ax = 4;
    constexpr int ay = 3;
    FFTPlan3D full(nx, ny, nz);
    PrunedFFT3D pruned(PrunedFFT3D::Layout::complex, nx, ny, nz, ax, ay, false);
    FftBuffer<fftw_complex> a(full.nr());
    FftBuffer<fftw_complex> b(full.nr());
    for (int z = 0; z < nz; ++z)
    {
        for (int y = 0; y < ny; ++y)
        {
            for (int x = 0; x < nx; ++x)
            {
                const int i = x + nx * (y + ny * z);
                const bool keep = in_window(x, y, ax, ay, ny, false);
                a.data()[i][0] = b.data()[i][0] = keep ? sample(i, 3) : 0;
                a.data()[i][1] = b.data()[i][1] = keep ? sample(i, 4) : 0;
            }
        }
    }
    full.c2c_bwd(a.data());
    pruned.backward(b.data());
    for (int i = 0; i < full.nr(); ++i)
    {
        EXPECT_NEAR(b.data()[i][0], a.data()[i][0], 1e-12) << i;
        EXPECT_NEAR(b.data()[i][1], a.data()[i][1], 1e-12) << i;
    }
}

TEST(PrunedFFT3D, ApplyRealShiftsComplexModeByNyquistFrequency)
{
    // Multiplication by (-1)^z shifts l by nz/2 with no change in phase.
    constexpr int nx = 9;
    constexpr int ny = 7;
    constexpr int nz = 6;
    PrunedFFT3D fft(PrunedFFT3D::Layout::complex, nx, ny, nz, 4, 3, false);
    FftBuffer<fftw_complex> grid(fft.nr());
    std::vector<AccReal> field(fft.nr());
    for (int i = 0; i < fft.nr(); ++i)
    {
        grid.data()[i][0] = grid.data()[i][1] = 0;
        field[i] = (i / (nx * ny)) % 2 ? -1 : 1;
    }
    constexpr int mode = 2 + nx * (1 + ny);
    grid.data()[mode][0] = 0.5;
    grid.data()[mode][1] = -1;
    fft.apply_real(grid.data(), field.data());
    for (int z = 0; z < nz; ++z)
    {
        const auto& value = grid.data()[2 + nx * (1 + ny * z)];
        const double weight = z == 1 + nz / 2 ? fft.nr() : 0;
        EXPECT_NEAR(value[0], 0.5 * weight, 1e-12);
        EXPECT_NEAR(value[1], -weight, 1e-12);
    }
}

TEST(PrunedFFT3D, R2cMatchesFullTransformInsideMirroredWindow)
{
    // ny = 5 with a three-row mirrored window overlaps itself: the plan
    // falls back to every row and must still match.
    for (const auto& [ny, ay] : {std::pair{8, 3}, std::pair{5, 3}})
    {
        SCOPED_TRACE(ny);
        constexpr int nx = 10;
        constexpr int nz = 4;
        constexpr int ax = 4;
        FFTPlan3D full(nx, ny, nz);
        PrunedFFT3D pruned(PrunedFFT3D::Layout::half_complex, nx, ny, nz, ax, ay, true);
        ASSERT_EQ(pruned.nc(), full.nc());
        FftBuffer<AccReal> field(full.nr());
        for (int i = 0; i < full.nr(); ++i)
            field.data()[i] = sample(i, 5);
        FftBuffer<fftw_complex> a(full.nc());
        FftBuffer<fftw_complex> b(full.nc());
        full.r2c(field.data(), a.data());
        pruned.r2c(field.data(), b.data());
        const int pitch = nx / 2 + 1;
        const bool overlapping = 2 * ay >= ny;
        for (int z = 0; z < nz; ++z)
        {
            for (int y = 0; y < ny; ++y)
            {
                for (int x = 0; x < pitch; ++x)
                {
                    if (!overlapping && !in_window(x, y, ax, ay, ny, true))
                        continue;
                    if (overlapping && x >= ax)
                        continue;
                    const int i = x + pitch * (y + ny * z);
                    EXPECT_NEAR(b.data()[i][0], a.data()[i][0], 1e-12) << i;
                    EXPECT_NEAR(b.data()[i][1], a.data()[i][1], 1e-12) << i;
                }
            }
        }
    }
}

TEST(PrunedFFT3D, C2rConsumeMatchesFullTransformOfWindowedModes)
{
    constexpr int nx = 10;
    constexpr int ny = 8;
    constexpr int nz = 4;
    constexpr int ax = 4;
    constexpr int ay = 3;
    FFTPlan3D full(nx, ny, nz);
    PrunedFFT3D pruned(PrunedFFT3D::Layout::half_complex, nx, ny, nz, ax, ay, true);
    // Keep |k_y| < ay only (rows ny - ay + 1 … ny - 1 and 0 … ay - 1): a
    // ±k-symmetric set, so the truncated spectrum of a real field stays
    // Hermitian and both inverses are well defined.
    FftBuffer<AccReal> field(full.nr());
    FftBuffer<AccReal> expected(full.nr());
    FftBuffer<AccReal> actual(full.nr());
    for (int i = 0; i < full.nr(); ++i)
        field.data()[i] = sample(i, 6);
    FftBuffer<fftw_complex> a(full.nc());
    FftBuffer<fftw_complex> b(full.nc());
    full.r2c(field.data(), a.data());
    const int pitch = nx / 2 + 1;
    for (int z = 0; z < nz; ++z)
    {
        for (int y = 0; y < ny; ++y)
        {
            for (int x = 0; x < pitch; ++x)
            {
                const int i = x + pitch * (y + ny * z);
                if (!in_window(x, y, ax, ay, ny, true) || y == ny - ay)
                    a.data()[i][0] = a.data()[i][1] = 0;
                b.data()[i][0] = a.data()[i][0];
                b.data()[i][1] = a.data()[i][1];
            }
        }
    }
    full.c2r_consume(a.data(), expected.data());
    pruned.c2r_consume(b.data(), actual.data());
    for (int i = 0; i < full.nr(); ++i)
        EXPECT_NEAR(actual.data()[i], expected.data()[i], 1e-11) << i;
}

TEST(Fft, BelowNyquistExcludesBothEdgesAndAliasedImages)
{
    EXPECT_TRUE(below_nyquist(-3, 2, -1, 8, 6, 4));
    EXPECT_FALSE(below_nyquist(4, 0, 0, 8, 6, 4));
    EXPECT_FALSE(below_nyquist(0, -3, 0, 8, 6, 4));
    EXPECT_FALSE(below_nyquist(0, 0, 4, 8, 6, 4));
}
