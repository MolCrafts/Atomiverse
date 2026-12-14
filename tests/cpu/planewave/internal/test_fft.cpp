/// @file tests/cpu/planewave/internal/test_fft.cpp
/// @brief Unit tests of `FFTPlan3D` (cpu/planewave/internal/fft.h).
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/planewave/internal/fft.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <random>
#include <vector>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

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

TEST(FFTPlan3D, C2cFwdMeasuredPreservesPhaseAndRoundTrips) {
    constexpr int width = 7;
    FFTPlan3D plan(width, 6, 5, FFTPlan3D::ComplexPlanning::measure);
    FFTWBuffer<fftw_complex> buffer(plan.nr());
    auto* grid = buffer.data();
    for (int index = 0; index < plan.nr(); ++index) {
        grid[index][0] = 0;
        grid[index][1] = index == 1 ? 1 : 0;
    }
    plan.c2c_fwd(grid);
    for (int index = 0; index < plan.nr(); ++index) {
        const double phase = 2 * std::numbers::pi * (index % width) / width;
        EXPECT_NEAR(grid[index][0], std::sin(phase), 1e-12);
        EXPECT_NEAR(grid[index][1], std::cos(phase), 1e-12);
    }
    plan.c2c_bwd(grid);
    for (int index = 0; index < plan.nr(); ++index) {
        EXPECT_NEAR(grid[index][0] / plan.nr(), 0, 1e-12);
        EXPECT_NEAR(grid[index][1] / plan.nr(), index == 1 ? 1 : 0, 1e-12);
    }
}
