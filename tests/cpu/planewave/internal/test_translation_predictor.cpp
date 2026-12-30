/// @file tests/cpu/planewave/internal/test_translation_predictor.cpp
/// @brief Translation sectors of a local Fourier Hamiltonian.
#include "atomiverse/cpu/planewave/internal/translation_predictor.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using namespace ATV::cpu::pw::internal;
using Complex = std::complex<double>;

TEST(TranslationPredictor, StepReconstructsStandingWavesAndRejectsBrokenPeriod)
{
    // Three cells along y, V = 2 v cos(3y). In the truncated basis
    // h_y = -2..2 the residues ±1 are two conjugate 2x2 matrices
    // [[1/2,v],[v,2]], and residue zero is the constant orbital.
    constexpr int n = 18;
    constexpr double v = .25;
    GVectorList modes;
    for (int i = -2; i <= 2; ++i)
    {
        modes.h.push_back(0);
        modes.k.push_back(i);
        modes.l.push_back(0);
        modes.g.emplace_back(0, i, 0);
        modes.ekin.push_back(.5 * i * i);
    }
    GVectorList density;
    density.h = density.l = {0, 0, 0, 0};
    density.k = {-3, 3, -1, 1};
    density.g = {{0, -3, 0}, {0, 3, 0}, {0, -1, 0}, {0, 1, 0}};
    const std::array<Complex, 4> potential{v, v, 0, 0};
    PWWorkspace ws;
    ws.bind({modes});
    ws.omega = 1;
    ws.fft_nx = ws.fft_nz = 1;
    ws.fft_ny = ws.nr = n;
    ws.V_eff_G = {v, v, 0., 0.};
    ws.V_eff_r.resize({n});
    for (int i = 0; i < n; ++i)
        ws.V_eff_r[i] = 2 * v * std::cos(6 * std::numbers::pi * i / n);
    TranslationPredictor guess({density, potential, 1}, ws, ws, 3);
    std::array<double, n> rho{};
    const auto step = [&] { return guess.step(ws, ws, .5, 1e-11, DavidsonSolver::TrialRefinement::full, rho.data()); };
    ASSERT_TRUE(guess.available());
    ASSERT_TRUE(step());
    const double split = std::hypot(.75, v);
    EXPECT_NEAR(ws.eigenvalues[0], 0, 1e-13);
    for (int b : {1, 2})
    {
        EXPECT_NEAR(ws.eigenvalues[b], 1.25 - split, 1e-13);
        for (int i = 0; i < 5; ++i)
            EXPECT_EQ(ws.wfc(b, i), std::conj(ws.wfc(b, 4 - i)));
    }
    for (int i = 0; i < n; ++i)
        EXPECT_NEAR(rho[i], 3 - ws.V_eff_r[i] / split, 1e-12);
    const auto initial = rho;
    ws.V_eff_G[2] = ws.V_eff_G[3] = .005;
    for (int i = 0; i < n; ++i)
        ws.V_eff_r[i] += .01 * std::cos(2 * std::numbers::pi * i / n);
    EXPECT_FALSE(step());
    EXPECT_FALSE(guess.available());
    EXPECT_EQ(initial, rho);
}

TEST(TranslationPredictor, StepPreservesDisplacedKineticEnergies)
{
    // At k=1/4 with two cells, the lowest kinetic modes are h=0,-1.
    PWWorkspace ws;
    GVectorList g;
    g.kvec = {.25, 0, 0};
    for (int h = -2; h <= 1; ++h)
    {
        g.h.push_back(h);
        g.k.push_back(0);
        g.l.push_back(0);
        g.g.emplace_back(h, 0, 0);
        g.ekin.push_back(.5 * (h + .25) * (h + .25));
    }
    ws.bind({g});
    ws.omega = 2;
    ws.fft_ny = ws.fft_nz = 1;
    ws.fft_nx = ws.nr = 12;
    ws.V_eff_G = {0., 0., -.5, 0.};
    ws.V_eff_r.resize({12});
    const std::array<Complex, 4> potential{0, 0, -.5, 0};
    TranslationPredictor guess({g, potential, 2}, ws, ws, 2);
    std::array<double, 12> rho{};
    // A constant shift on the warm sweep moves both eigenvalues equally.
    for (double shift : {-.5, -.375})
    {
        ws.V_eff_G[2] = shift;
        ws.V_eff_r.fill(shift);
        rho.fill(0);
        ASSERT_TRUE(guess.step(ws, ws, 1, 1e-11, DavidsonSolver::TrialRefinement::fixed_warm, rho.data()));
        EXPECT_NEAR(ws.eigenvalues[0], .03125 + shift, 1e-13);
        EXPECT_NEAR(ws.eigenvalues[1], .28125 + shift, 1e-13);
        for (double r : rho)
            EXPECT_NEAR(r, 2, 1e-12);
    }
}
} // namespace
