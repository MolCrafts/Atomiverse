/// @file tests/cpu/planewave/internal/test_fft.cpp
/// @brief Unit tests of `FFTPlan3D` (cpu/planewave/internal/fft.h).
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/planewave/internal/fft.h"
#include <gtest/gtest.h>
#include <random>
#include <vector>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

TEST(FFTPlan3D, C2rConsumeTransformsDisposableSpectrumIntoOffsetOutput) {
    FFTPlan3D plan(8, 6, 4);
    FFTWBuffer<fftw_complex> spectrum(plan.nc());
    FFTWBuffer<AccReal> samples(plan.nr() + 1);
    std::fill_n(samples.data(), plan.nr() + 1, 0.25);
    plan.r2c(samples.data(), spectrum.data());
    for (int point = 0; point < plan.nr(); ++point)
        EXPECT_EQ(samples.data()[point], 0.25);
    plan.c2r_consume(spectrum.data(), samples.data() + 1);
    EXPECT_EQ(samples.data()[0], 0.25);
    for (int point = 1; point <= plan.nr(); ++point)
        EXPECT_NEAR(samples.data()[point], 0.25 * plan.nr(), 1e-12);
}

TEST(FFTPlan3D, C2cFwdReusesPlanAcrossIndependentComplexGrids) {
    FFTPlan3D plan(48, 40, 36);
    for (double amplitude : {1.0, -0.5}) {
        FFTWBuffer<fftw_complex> grid(plan.nr());
        for (int point = 0; point < plan.nr(); ++point) {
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

TEST(FFTPlan3D, C2rInvertsR2cUpToGridSize) {
    int nx = 12, ny = 12, nz = 12;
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
    const AccReal norm = AccReal(1) / static_cast<AccReal>(nr);
    AccReal max_err = 0;
    for (int i = 0; i < nr; ++i)
        max_err = std::max(max_err, std::abs(back[i] * norm - orig[i]));
    fftw_free(cbuf);
    EXPECT_LT(static_cast<double>(max_err), 1e-10);
}
