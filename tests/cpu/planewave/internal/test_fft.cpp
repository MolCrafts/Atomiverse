/// @file tests/cpu/planewave/internal/test_fft.cpp
/// @brief Unit tests of `FFTPlan3D` (cpu/planewave/internal/fft.h).
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/planewave/internal/fft.h"
#include <gtest/gtest.h>
#include <random>
#include <vector>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

TEST(FFTPlan3D, R2cAlignedMatchesPreservingTransformOnOddGrid) {
    FFTPlan3D plan(9, 7, 5);
    FFTWBuffer<AccReal> input(plan.nr());
    FFTWBuffer<fftw_complex> expected(plan.nc()), actual(plan.nc());
    for (int point = 0; point < plan.nr(); ++point)
        input.data()[point] = (point % 17) - 8;
    plan.r2c(input.data(), expected.data());
    plan.r2c_aligned(input.data(), actual.data());
    for (int mode = 0; mode < plan.nc(); ++mode)
        for (int part = 0; part < 2; ++part)
            EXPECT_DOUBLE_EQ(actual.data()[mode][part],
                             expected.data()[mode][part]);
}

TEST(FFTPlan3D, C2rAlignedDestructiveRecoversShiftedImpulse) {
    FFTPlan3D plan(8, 7, 5);
    FFTWBuffer<AccReal> values(plan.nr());
    FFTWBuffer<fftw_complex> half(plan.nc());
    for (int point = 0; point < plan.nr(); ++point)
        values.data()[point] = point == 53 ? 1 : 0;
    plan.r2c(values.data(), half.data());
    plan.c2r_aligned_destructive(half.data(), values.data());
    for (int point = 0; point < plan.nr(); ++point)
        EXPECT_NEAR(values.data()[point], point == 53 ? plan.nr() : 0, 1e-11);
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
