/// @file tests/cpu/planewave/internal/test_wave_fft.cpp
/// @brief Unit tests of cpu/planewave/internal/wave_fft.h: the pruned,
///        translated k-sphere FFT `WaveFFT` against the workspace's full
///        transform, and `reflected_modes`.
#include "atomiverse/cpu/planewave/internal/fft.h"
#include "atomiverse/cpu/planewave/internal/wave_fft.h"

#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>
#include <xtensor/generators/xbuilder.hpp>

using ATV::cpu::device::FftBuffer;
using namespace ATV;
using namespace ATV::cpu::pw::internal;

namespace
{
using Complex = std::complex<AccReal>;

// A box of modes h ∈ [-2, 2], k ∈ [k_lo, k_hi], l ∈ [-1, 1] on a 12×10×6
// grid with a smooth V_eff(r).
void sphere_problem(PWWorkspace& ws, GVectorList& modes, int k_lo, int k_hi)
{
    constexpr int nx = 12;
    constexpr int ny = 10;
    constexpr int nz = 6;
    modes = {};
    for (int h = -2; h <= 2; ++h)
    {
        for (int k = k_lo; k <= k_hi; ++k)
        {
            for (int l = -1; l <= 1; ++l)
            {
                modes.h.push_back(h);
                modes.k.push_back(k);
                modes.l.push_back(l);
                modes.g.emplace_back(static_cast<double>(h), static_cast<double>(k), static_cast<double>(l));
                modes.ekin.push_back(0.1 * (h * h + k * k + l * l));
            }
        }
    }
    ws.n_g = modes.count();
    ws.gvec = &modes;
    ws.fft_nx = nx;
    ws.fft_ny = ny;
    ws.fft_nz = nz;
    ws.nr = nx * ny * nz;
    ws.fft = std::make_unique<FFTPlan3D>(nx, ny, nz);
    ws.V_eff_r = xt::zeros<AccReal>({static_cast<std::size_t>(ws.nr)});
    for (int z = 0; z < nz; ++z)
    {
        for (int y = 0; y < ny; ++y)
        {
            for (int x = 0; x < nx; ++x)
            {
                ws.V_eff_r[x + nx * (y + ny * z)] =
                    0.3 * std::cos(2 * M_PI * (x / 12.0 + 2.0 * y / 10)) - 0.2 * std::sin(2 * M_PI * z / 6.0);
            }
        }
    }
}

std::vector<Complex> band(int n)
{
    std::vector<Complex> psi(n);
    for (int i = 0; i < n; ++i)
        psi[i] = {std::sin(0.3 * i + 0.1), std::cos(0.7 * i)};
    return psi;
}
} // namespace

TEST(WaveFFT, PrepareRejectsInconsistentGrid)
{
    PWWorkspace ws;
    ws.fft_nx = ws.fft_ny = ws.fft_nz = 4;
    ws.nr = 63;
    WaveFFT fft;
    EXPECT_THROW(fft.prepare(ws), std::invalid_argument);
}

TEST(WaveFFT, ApplyLocalMatchesFullTransformForNarrowAndWideSpheres)
{
    // k ∈ [-2, 1] fits the six-row pruned window of ny = 10; k ∈ [-3, 3]
    // spans seven rows, so bind() falls back to the full transform.
    for (const auto& [k_lo, k_hi] : {std::pair{-2, 1}, std::pair{-3, 3}})
    {
        SCOPED_TRACE(k_hi);
        PWWorkspace ws;
        GVectorList modes;
        sphere_problem(ws, modes, k_lo, k_hi);
        const auto psi = band(ws.n_g);
        FftBuffer<fftw_complex> grid(ws.nr);
        std::vector<Complex> expected(ws.n_g);
        std::vector<Complex> actual(ws.n_g);
        WaveFFT{}.apply_local(ws, psi.data(), expected.data(), grid.data());
        WaveFFT pruned;
        pruned.prepare(ws);
        pruned.bind(ws);
        pruned.apply_local(ws, psi.data(), actual.data(), grid.data());
        for (int i = 0; i < ws.n_g; ++i)
            EXPECT_LT(std::abs(actual[i] - expected[i]), 1e-12) << i;
    }
}

TEST(WaveFFT, BindKeepsDensityOfTranslatedInverse)
{
    PWWorkspace ws;
    GVectorList modes;
    sphere_problem(ws, modes, -2, 1);
    const auto psi = band(ws.n_g);
    FftBuffer<fftw_complex> full(ws.nr);
    FftBuffer<fftw_complex> shifted(ws.nr);
    WaveFFT{}.inverse(ws, psi.data(), full.data());
    WaveFFT pruned;
    pruned.prepare(ws);
    pruned.bind(ws);
    pruned.inverse(ws, psi.data(), shifted.data());
    // Shifting every mode by G0 multiplies ψ(r) by exp(-i G0·r): the
    // magnitude is unchanged at every point.
    double a = 0;
    double b = 0;
    for (int i = 0; i < ws.nr; ++i)
    {
        a += full.data()[i][0] * full.data()[i][0] + full.data()[i][1] * full.data()[i][1];
        b += shifted.data()[i][0] * shifted.data()[i][0] + shifted.data()[i][1] * shifted.data()[i][1];
        const double pa = std::hypot(full.data()[i][0], full.data()[i][1]);
        const double pb = std::hypot(shifted.data()[i][0], shifted.data()[i][1]);
        EXPECT_NEAR(pa, pb, 1e-12) << i;
    }
    EXPECT_NEAR(a, b, 1e-10);
}

TEST(WaveFft, ReflectedModesPairsSymmetricSphereAndRejectsAsymmetric)
{
    PWWorkspace ws;
    GVectorList modes;
    sphere_problem(ws, modes, -2, 1);
    const auto partner = reflected_modes(ws);
    ASSERT_EQ(partner.size(), std::size_t(ws.n_g));
    // h ∈ [-2, 2], k ∈ [-2, 1], l ∈ [-1, 1]: reflection sums (0, -1, 0).
    for (int i = 0; i < ws.n_g; ++i)
    {
        const int j = partner[i];
        EXPECT_EQ(modes.h[i] + modes.h[j], 0);
        EXPECT_EQ(modes.k[i] + modes.k[j], -1);
        EXPECT_EQ(modes.l[i] + modes.l[j], 0);
        EXPECT_EQ(partner[j], i);
    }
    modes.h.back() = 3; // break the symmetry
    EXPECT_TRUE(reflected_modes(ws).empty());
}
