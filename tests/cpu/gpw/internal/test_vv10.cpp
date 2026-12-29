/// @file tests/cpu/gpw/internal/test_vv10.cpp
/// @brief Original VV10 on prescribed densities, without an SCF loop.
#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/vdw_df.h"
#include "cpu/gpw/internal/thread_width_helpers.h"

namespace
{
using namespace ATV::cpu::gpw;
using ATV::gpw::NonlocalCorrelation;
constexpr auto kOriginal = NonlocalCorrelation::vv10;

TEST(GpwVv10, EvaluateMatchesPeriodicPairSums)
{
    // PySCF 2.15.1 dft.numint._vv10nlc (5.9, .0093), FFT gradients
    // (zero Nyquist), inner images [-M,M]^3, M=2,4,8. Last two differ
    // by <1e-9 Ha. E, ∫nV and ∫n cos(2πx/L)V at M=8, β counted once.
    // Two exp(-1.25 r²) peaks at (9 ± d/2,9,9) normalized to 2 electrons.
    struct Pin
    {
        double distance, energy, nv, hv;
    };
    constexpr Pin pins[] = {{3., 0.009593972618468068, 0.009440875813011607, -0.00805086873923708},
                            {6., 0.009684044092336143, 0.009554355343114404, -0.004704213899827288}};
    const UniformGrid grid{{12, 12, 12}, {18., 18., 18.}};
    for (const auto& pin : pins)
    {
        std::vector<double> rho(grid.npts());
        std::vector<double> wave(grid.npts());
        for (long i = 0; i < grid.npts(); ++i)
        {
            double r[3]{};
            grid.point(i, r);
            wave[i] = std::cos(2 * std::numbers::pi * r[0] / 18);
            for (double sign : {-1., 1.})
            {
                const double x = std::remainder(r[0] - 9 + sign * pin.distance / 2, 18.);
                const double y = r[1] - 9;
                const double z = r[2] - 9;
                rho[i] += std::exp(-1.25 * (x * x + y * y + z * z));
            }
        }
        const double scale = 2 / (grid.weight() * std::accumulate(rho.begin(), rho.end(), 0.));
        for (double& n : rho)
            n *= scale;
        const auto result = internal::NonlocalGrid(grid, kOriginal).evaluate(rho, true);
        ASSERT_EQ(result.v_r.size(), rho.size());
        double nv = 0;
        double hv = 0;
        for (std::size_t i = 0; i < rho.size(); ++i)
        {
            const double term = grid.weight() * rho[i] * result.v_r[i];
            nv += term;
            hv += wave[i] * term;
        }
        EXPECT_NEAR(result.energy, pin.energy, 1e-6);
        EXPECT_NEAR(nv, pin.nv, 1e-5);
        EXPECT_NEAR(hv, pin.hv, 1e-5);
        EXPECT_GT(
            std::abs(internal::NonlocalGrid(grid, NonlocalCorrelation::rvv10).evaluate(rho, false).energy - pin.energy),
            1e-6);
    }
}

TEST(GpwVv10, EvaluateMatchesUniformLattice)
{
    // For a constant density g=h. The VV10 kernel reduces to -3/(4g³).
    // The derivative for a uniform increment is the potential at every point.
    // Odd side counts put all offsets strictly inside the nearest cell.
    const UniformGrid grid{{3, 3, 3}, {6., 6., 6.}};
    constexpr double n = .02;
    constexpr double pi = std::numbers::pi;
    const double beta = std::pow(3 / (5.9 * 5.9), .75) / 32;
    const double omega = std::sqrt(4 * pi * n / 3);
    const double kappa = 1.5 * pi * 5.9 * std::pow(n / (9 * pi), 1. / 6);
    double per_electron = beta;
    double potential = beta;
    // 3*(2*8+1) points per axis at spacing 2 Bohr.
    for (int i = -25; i <= 25; ++i)
    {
        for (int j = -25; j <= 25; ++j)
        {
            for (int k = -25; k <= 25; ++k)
            {
                const double d = 4. * (i * i + j * j + k * k);
                const double g = kappa + omega * d;
                const double term = -3 * grid.weight() * n / (8 * g * g * g);
                per_electron += term;
                potential += term * (2 - 3 * (kappa / 6 + omega * d / 2) / g);
            }
        }
    }
    const auto result = internal::NonlocalGrid(grid, kOriginal).evaluate(std::vector<double>(grid.npts(), n), true);
    EXPECT_NEAR(result.energy, 216 * n * per_electron, 1e-6);
    for (double v : result.v_r)
        EXPECT_NEAR(v, potential, 1e-6);
}

TEST(GpwVv10, EvaluateIncludesThresholdAndExactSelf)
{
    // A single occupied sample has zero spectral gradient at its center.
    // At a separation of 10000 Bohr its nearest image changes the self
    // term by less than 1e-12 relative (kernel decays as R^-6).
    const UniformGrid grid{{2, 2, 2}, {20000., 20000., 20000.}};
    std::vector<double> rho(grid.npts(), 0.);
    rho.front() = std::nextafter(1e-8, 0.);
    internal::NonlocalGrid functional(grid, kOriginal);
    const auto& empty = functional.evaluate(rho, true);
    const double* storage = empty.v_r.data();
    EXPECT_EQ(empty.energy, 0.);
    EXPECT_EQ(empty.v_r, std::vector<double>(rho.size(), 0.));
    rho.front() = 1e-8;
    const auto isolated = functional.evaluate(rho, true);
    EXPECT_EQ(storage, empty.v_r.data());
    constexpr double b = 5.9;
    constexpr double pi = std::numbers::pi;
    const double beta = std::pow(3 / (b * b), .75) / 32;
    const double q = grid.weight() * rho.front();
    const double kappa = 1.5 * pi * b * std::pow(rho.front() / (9 * pi), 1. / 6);
    const double self = -3 * q / (8 * kappa * kappa * kappa);
    EXPECT_NEAR(isolated.energy, q * (beta + self), 1e-10 * q * std::abs(self));
    EXPECT_NEAR(isolated.v_r.front(), beta + 1.5 * self, 1e-10 * std::abs(self));
    rho.front() = 0;
    const auto& cleared = functional.evaluate(rho, true);
    EXPECT_EQ(cleared.energy, 0.);
    EXPECT_EQ(cleared.v_r, std::vector<double>(rho.size(), 0.));
    rho.front() = 1e-8;
    const auto& repeated = functional.evaluate(rho, true);
    EXPECT_EQ(repeated.energy, isolated.energy);
    EXPECT_EQ(repeated.v_r, isolated.v_r);
    EXPECT_EQ(storage, repeated.v_r.data());
}

TEST(GpwVv10, EvaluateDifferentiatesAcrossInactivePoints)
{
    const UniformGrid grid{{5, 6, 7}, {8., 9., 10.}};
    std::vector<double> rho(grid.npts());
    for (std::size_t i = 0; i < rho.size(); ++i)
        rho[i] = .02 + .008 * std::sin(.17 * static_cast<double>(i));
    rho[0] = -1e-4;
    const auto result = internal::NonlocalGrid(grid, kOriginal).evaluate(rho, true);
    // Perturb only an inactive sample, which enters through the full FFT gradient.
    constexpr double delta = 1e-6;
    rho[0] += delta;
    const auto plus = internal::NonlocalGrid(grid, kOriginal).evaluate(rho, false);
    rho[0] -= 2 * delta;
    const auto minus = internal::NonlocalGrid(grid, kOriginal).evaluate(rho, false);
    EXPECT_TRUE(plus.v_r.empty());
    EXPECT_GT(std::abs(result.v_r.front()), 1e-8);
    EXPECT_NEAR(result.v_r.front(), (plus.energy - minus.energy) / (2 * delta * grid.weight()), 1e-9);
}

TEST(GpwVv10, EvaluatePreservesTranslationsAndThreadOrder)
{
    const atv_test::gpw::WidthRestorer restorer;
    const UniformGrid grid{{6, 5, 4}, {9., 7., 8.}};
    std::vector<double> rho(grid.npts());
    for (std::size_t i = 0; i < rho.size(); ++i)
        rho[i] = .03 + .008 * std::cos(.19 * static_cast<double>(i));
    atv_test::gpw::set_width(1);
    const auto serial = internal::NonlocalGrid(grid, kOriginal).evaluate(rho, true);
    EXPECT_DOUBLE_EQ(serial.energy, internal::NonlocalGrid(grid, kOriginal).evaluate(rho, false).energy);
    for (int width : {2, 4, 8})
    {
        atv_test::gpw::set_width(width);
        const auto parallel = internal::NonlocalGrid(grid, kOriginal).evaluate(rho, true);
        EXPECT_EQ(serial.energy, parallel.energy);
        EXPECT_EQ(serial.v_r, parallel.v_r);
    }
    const int plane = grid.n[1] * grid.n[2];
    std::ranges::rotate(rho, rho.begin() + plane);
    const auto translated = internal::NonlocalGrid(grid, kOriginal).evaluate(rho, true);
    EXPECT_NEAR(serial.energy, translated.energy, 1e-13);
    for (std::size_t i = 0; i < rho.size(); ++i)
        EXPECT_NEAR(serial.v_r[(i + plane) % rho.size()], translated.v_r[i], 1e-13);
}

TEST(GpwVv10, EvaluatePeriodicGaussianArray)
{
    // PySCF 2.15.1 dft.numint._vv10nlc, b=5.9, C=0.0093, 17³ inner images,
    // spectral gradients, beta counted once. Check the translation by one site.
    const UniformGrid grid{{32, 32, 32}, {40., 40., 40.}};
    std::vector<double> rho(grid.npts());
    for (long i = 0; i < grid.npts(); ++i)
    {
        double r[3]{};
        grid.point(i, r);
        double r2 = 0;
        for (double x : r)
        {
            const double dx = std::remainder(x - 5., 10.);
            r2 += dx * dx;
        }
        rho[i] = std::exp(-1.25 * r2);
    }
    const double scale = 64 / (grid.weight() * std::accumulate(rho.begin(), rho.end(), 0.));
    for (double& n : rho)
        n *= scale;
    const auto result = internal::NonlocalGrid(grid, kOriginal).evaluate(rho, true);
    EXPECT_NEAR(result.energy, 0.30936376979337304, 1e-6);
    double error = 0;
    for (std::size_t i = 0; i < rho.size(); ++i)
    {
        error =
            std::max(error, std::abs(result.v_r.at(i) - result.v_r.at((i + std::size_t{8} * 32 * 32) % rho.size())));
    }
    EXPECT_LE(error, 1e-10);
}
} // namespace
