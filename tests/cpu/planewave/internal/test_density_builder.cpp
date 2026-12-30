/// @file tests/cpu/planewave/internal/test_density_builder.cpp
/// @brief Unit tests of `cpu::pw::internal::DensityBuilder`
///        (cpu/planewave/internal/density_builder.h): residual measurement,
///        linear and joint-spin Pulay mixing, and history reset.
#include "atomiverse/cpu/planewave/internal/density_builder.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <xtensor/generators/xbuilder.hpp>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

namespace
{
using Complex = std::complex<AccReal>;

/// Two-spin, three-mode workspace with equal spin densities {1, a, a}.
void seed_spin_density(PWWorkspace& ws, AccReal amplitude = static_cast<AccReal>(.01))
{
    const xt::xarray<Complex> initial = {1., amplitude, amplitude};
    ws.rho_spin_G = {initial, initial};
    ws.rho_spin_G_old = ws.rho_spin_G;
    ws.rho_G = xt::xarray<Complex>{2., 2 * amplitude, 2 * amplitude};
    ws.rho_G_old = ws.rho_G;
}

/// Opposite-spin fields whose errors cancel in the total density.
void opposite_spin_workspace(PWWorkspace& ws, double damping)
{
    ws.n_g = 3;
    ws.nspin = 2;
    ws.mix_beta = damping;
    ws.rho_G = xt::xarray<Complex>{2., 0., 0.};
    ws.rho_G_old = ws.rho_G;
    ws.rho_spin_G = {xt::xarray<Complex>{1., 0., 0.}, xt::xarray<Complex>{1., 0., 0.}};
    ws.rho_spin_G_old = ws.rho_spin_G;
}
} // namespace

TEST(DensityBuilder, FinishReturnsUnmixedResidualAndMixesLinearly)
{
    for (const AccReal damping : {static_cast<AccReal>(0), static_cast<AccReal>(.25), static_cast<AccReal>(.8)})
    {
        GVectorList modes;
        PWWorkspace ws;
        ws.fft_nx = 8;
        ws.fft_ny = ws.fft_nz = 4;
        ws.nr = 8 * 4 * 4;
        ws.nc = 5 * 4 * 4;
        ws.fft = std::make_unique<FFTPlan3D>(8, 4, 4);
        modes.h = {0, 1, -1};
        modes.k = modes.l = {0, 0, 0};
        ws.gvec = &modes;
        ws.n_g = 3;
        ws.mix_beta = damping;
        ws.rho_G = xt::xarray<Complex>{1., .02, .02};
        const auto input = ws.rho_G;
        const xt::xarray<Complex> output = {1., Complex(.3, .2), Complex(.3, -.2)};
        DensityBuilder builder;
        builder.prepare(ws);
        builder.begin(ws);
        // An analytic real Fourier field, independent of the FFT extractor.
        for (int z = 0; z < 4; ++z)
        {
            for (int y = 0; y < 4; ++y)
            {
                for (int x = 0; x < 8; ++x)
                {
                    const double phase = 2 * M_PI * x / 8;
                    builder.accumulation()[x + 8 * (y + 4 * z)] = 1 + .6 * std::cos(phase) - .4 * std::sin(phase);
                }
            }
        }
        EXPECT_NEAR(builder.finish(ws), std::sqrt(2 * (.28 * .28 + .2 * .2)), 1e-14);
        for (int g = 0; g < 3; ++g)
        {
            EXPECT_EQ(ws.rho_G_old[g], input[g]);
            EXPECT_NEAR(std::abs(ws.rho_G[g] - (input[g] + damping * (output[g] - input[g]))), 0, 1e-14);
        }
    }
}

TEST(DensityBuilder, FinishScreensPulayHistoryButMeasuresBareDensityError)
{
    // 2 + cos(x/2) + cos(x) on a 4π Bohr cell. The Fourier amplitudes
    // 1/2 at |G| = 1/2 and 1 acquire Kerker factors 1/2 and 4/5.
    GVectorList modes;
    modes.h = {0, 1, 2};
    modes.k = modes.l = {0, 0, 0};
    modes.g = {{0, 0, 0}, {.5, 0, 0}, {1, 0, 0}};
    PWWorkspace ws;
    ws.gvec = &modes;
    ws.n_g = 3;
    ws.nr = ws.fft_nx = 8;
    ws.fft_ny = ws.fft_nz = 1;
    ws.nc = 5;
    ws.fft = std::make_unique<FFTPlan3D>(8, 1, 1);
    ws.mix_beta = .5;
    ws.rho_G = xt::xarray<Complex>{1., 0., 0.};
    DensityBuilder builder;
    builder.prepare(ws);
    for (int i = 0; i < ws.nr; ++i)
    {
        const double phase = 2 * M_PI * i / ws.nr;
        builder.accumulation()[i] = 2 + std::cos(phase) + std::cos(2 * phase);
    }
    EXPECT_NEAR(builder.finish(ws, DensityBuilder::Preconditioner::kerker), std::sqrt(1.5), 1e-14);
    ASSERT_EQ(ws.pulay_res.size(), 1u);
    EXPECT_NEAR(std::abs(ws.pulay_res.front()[1] - .25), 0, 1e-14);
    EXPECT_NEAR(std::abs(ws.pulay_res.front()[2] - .4), 0, 1e-14);
    EXPECT_NEAR(std::abs(ws.rho_G[0] - 1.5), 0, 1e-14);
    EXPECT_NEAR(std::abs(ws.rho_G[1] - .125), 0, 1e-14);
    EXPECT_NEAR(std::abs(ws.rho_G[2] - .2), 0, 1e-14);
}

TEST(DensityBuilder, MixSpinMeasuresJointResidualThatTotalDensityHides)
{
    for (double damping : {0.25, 0.8})
    {
        PWWorkspace ws;
        opposite_spin_workspace(ws, damping);
        const xt::xarray<Complex> alpha = {1., Complex(.3, .2), Complex(.3, -.2)};
        const xt::xarray<Complex> beta = {1., Complex(-.3, -.2), Complex(-.3, .2)};
        DensityBuilder builder;
        builder.prepare(ws);
        EXPECT_NEAR(builder.mix_spin(ws, alpha, beta), std::sqrt(.52), 1e-14);
        for (int g = 0; g < 3; ++g)
            EXPECT_EQ(ws.rho_G[g], g == 0 ? Complex(2.) : Complex(0.));
        EXPECT_EQ(ws.rho_spin_G[0][1], damping * alpha[1]);
        EXPECT_EQ(ws.rho_spin_G[1][1], damping * beta[1]);
        EXPECT_EQ(ws.rho_spin_G_old[0][1], Complex(0.));
    }
}

TEST(DensityBuilder, MixSpinRejectsShapeMismatchWithoutChangingState)
{
    for (double damping : {0.25, 0.8})
    {
        PWWorkspace ws;
        opposite_spin_workspace(ws, damping);
        const xt::xarray<Complex> alpha = {1., Complex(.3, .2), Complex(.3, -.2)};
        const xt::xarray<Complex> beta = {1., Complex(-.3, -.2), Complex(-.3, .2)};
        DensityBuilder builder;
        builder.prepare(ws);
        builder.mix_spin(ws, alpha, beta); // Leaves one history entry.
        const auto before = ws.rho_spin_G;
        const auto history_size = ws.pulay_res.size();
        const xt::xarray<Complex> wrong = {1., 0.};
        EXPECT_THROW(builder.mix_spin(ws, alpha, wrong), std::invalid_argument);
        for (int spin = 0; spin < 2; ++spin)
        {
            for (int g = 0; g < 3; ++g)
                EXPECT_EQ(ws.rho_spin_G[spin][g], before[spin][g]);
        }
        EXPECT_EQ(ws.pulay_res.size(), history_size);
        EXPECT_EQ(ws.pulay_rho.size(), history_size);
    }
}

TEST(DensityBuilder, MixSpinPulayHandlesStiffLinearMapsAndSingularHistory)
{
    PWWorkspace ws;
    ws.n_g = 3;
    ws.nspin = 2;
    ws.mix_beta = static_cast<AccReal>(.7);
    DensityBuilder builder;
    seed_spin_density(ws);
    // Preparation may see a current wave sphere smaller than the physical
    // density sphere; joint scratch follows rho_G, not the transient n_g.
    ws.n_g = 1;
    builder.prepare(ws);
    ws.n_g = 3;
    // Fixed linear beta=.7 is unstable for F(x)=-3x and F(x)=-100x.
    // Joint Pulay cancels either affine error from two samples; later calls
    // exercise dependent and zero residual histories without losing charge.
    // These are fixed sequences of method calls, with no SCF or stop rule.
    for (const AccReal amplitude : {static_cast<AccReal>(.01), static_cast<AccReal>(1e-12)})
    {
        for (const AccReal slope : {static_cast<AccReal>(-3), static_cast<AccReal>(-100)})
        {
            seed_spin_density(ws, amplitude);
            builder.reset(ws);
            for (int call = 0; call < 8; ++call)
            {
                auto alpha = ws.rho_spin_G[0];
                auto beta = ws.rho_spin_G[1];
                AccReal state2 = 0;
                for (int g = 1; g < 3; ++g)
                {
                    alpha[g] *= slope;
                    beta[g] *= slope;
                    state2 += std::norm(ws.rho_spin_G[0][g]) + std::norm(ws.rho_spin_G[1][g]);
                }
                const AccReal expected = (static_cast<AccReal>(1) - slope) * std::sqrt(state2);
                EXPECT_NEAR(builder.mix_spin(ws, alpha, beta), expected, AccReal(1e-14) * (AccReal(1) + expected));
                EXPECT_NEAR(ws.rho_G[0].real(), AccReal(2), 1e-13);
                EXPECT_EQ(ws.rho_G[0].imag(), AccReal(0));
                EXPECT_EQ(ws.mix_beta, AccReal(.7));
            }
            for (int spin = 0; spin < 2; ++spin)
            {
                for (int g = 1; g < 3; ++g)
                    EXPECT_LT(std::abs(ws.rho_spin_G[spin][g]), amplitude * 1e-8);
            }
        }
    }
}

TEST(DensityBuilder, ResetDiscardsHistorySoNextMixIsLinear)
{
    PWWorkspace ws;
    ws.n_g = 3;
    ws.nspin = 2;
    ws.mix_beta = static_cast<AccReal>(.7);
    DensityBuilder builder;
    seed_spin_density(ws);
    builder.prepare(ws);
    // Leave a Pulay history from a stiff linear map (F(x)=-3x) to discard.
    for (int call = 0; call < 3; ++call)
    {
        auto alpha = ws.rho_spin_G[0];
        auto beta = ws.rho_spin_G[1];
        for (int g = 1; g < 3; ++g)
        {
            alpha[g] *= static_cast<AccReal>(-3);
            beta[g] *= static_cast<AccReal>(-3);
        }
        builder.mix_spin(ws, alpha, beta);
    }
    // Reset discards the previous physical density history. The first update
    // reads the live fraction and is ordinary linear mixing.
    for (AccReal fraction : {static_cast<AccReal>(.7), static_cast<AccReal>(.25)})
    {
        seed_spin_density(ws);
        ws.mix_beta = fraction;
        builder.reset(ws);
        const xt::xarray<Complex> output = {1., -.03, -.03};
        builder.mix_spin(ws, output, output);
        EXPECT_NEAR(ws.rho_spin_G[0][1].real(), .01 - .04 * fraction, 1e-15);
        EXPECT_EQ(ws.mix_beta, fraction);
        EXPECT_EQ(ws.pulay_res.size(), 1u);
        EXPECT_EQ(ws.pulay_rho.size(), 1u);
    }
}

TEST(DensityBuilder, AccumulateKpointWeightsReflectedPairsAndComplexTails)
{
    GVectorList modes;
    modes.h = {-1, 0};
    modes.k = modes.l = {0, 0};
    PWWorkspace ws;
    ws.gvec = &modes;
    ws.n_g = 2;
    ws.omega = 5;
    ws.fft_nx = 8;
    ws.fft_ny = ws.fft_nz = 4;
    ws.nr = 128;
    ws.nc = 80;
    ws.fft = std::make_unique<FFTPlan3D>(8, 4, 4);
    ws.eigenvalues = xt::zeros<AccReal>({5});
    const Complex i(0, 1);
    ws.wfc = {{Complex(1), Complex(1)}, {i, -i}, {i, Complex(0)}, {Complex(1), Complex(1)}, {i, -i}};
    DensityBuilder builder;
    builder.prepare(ws);
    for (const AccReal tail : {static_cast<AccReal>(-.25), static_cast<AccReal>(0), static_cast<AccReal>(.25)})
    {
        const AccReal occ[] = {.4, 1.6, .7, tail, .1};
        builder.begin(ws);
        builder.accumulate_kpoint(ws, .3, 5, occ);
        for (int j = 0; j < ws.nr; ++j)
        {
            const double x = std::cos(2 * M_PI * (j % 8) / 8);
            // |1 + exp(-ix)|² and |i(exp(-ix) - 1)|².
            const double sum = (.4 + tail) * (2 + 2 * x) + 1.7 * (2 - 2 * x) + .7;
            EXPECT_NEAR(builder.accumulation()[j], .3 * sum / 5, 1e-13);
        }
    }
}

TEST(DensityBuilder, ExtractPreservesSignedFourierModesAcrossBandGrids)
{
    GVectorList modes;
    modes.h = {0, 1};
    modes.k = modes.l = {0, 0};
    modes.g.resize(2);
    PWWorkspace full;
    PWWorkspace compact;
    PWWorkspace unused;
    full.bind({modes});
    full.nspin = 2;
    full.omega = 5;
    full.fft_nx = full.fft_ny = full.fft_nz = 8;
    full.fft = std::make_unique<FFTPlan3D>(8, 8, 8);
    full.nr = full.fft->nr();
    full.nc = full.fft->nc();
    const std::span<const GVectorList> spheres{&modes, 1};
    PWWorkspace& smallest = prepare_band_workspace(full, compact, spheres);
    ASSERT_EQ(&smallest, &compact);
    ASSERT_EQ(&prepare_band_workspace(smallest, unused, spheres), &compact);
    EXPECT_EQ(compact.nspin, full.nspin);
    EXPECT_LT(compact.nr, full.nr);
    for (auto* ws : {&full, &compact})
    {
        ws->eigenvalues = xt::zeros<AccReal>({2});
        ws->wfc = {{Complex(1), Complex(0, 1)}, {Complex(1), Complex(0, -1)}};
        DensityBuilder builder;
        builder.prepare(*ws);
        for (double tail : {0., .25, -.25})
        {
            const AccReal occ[]{.25, tail};
            builder.begin(*ws);
            builder.accumulate_kpoint(*ws, 1, 2, occ);
            xt::xarray<Complex> rho;
            builder.extract(*ws, rho);
            // Opposite phases cancel the mean for signed weights, not Q=1.
            EXPECT_NEAR(std::abs(rho[0] - 2 * (.25 + tail) / 5), 0, 1e-13);
            EXPECT_NEAR(std::abs(rho[1] - Complex(0, (.25 - tail) / 5)), 0, 1e-13);
        }
    }
}
