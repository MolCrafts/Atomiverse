/// @file tests/cpu/planewave/internal/test_projector_harmonics.cpp
/// @brief Unit tests of cpu/planewave/internal/projector_harmonics.h against
///        sphere quadrature, the addition theorem and finite differences.
#include "atomiverse/cpu/planewave/internal/projector_harmonics.h"

#include "cpu/planewave/internal/pw_test_helpers.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

using namespace ATV::cpu::pw::internal;
namespace
{
constexpr double pi = atv_test::planewave::kPi;

// Gauss–Legendre nodes and weights on [-1, 1] by Newton iteration.
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w)
{
    x.resize(n);
    w.resize(n);
    for (int i = 0; i < n; ++i)
    {
        double t = std::cos(pi * (i + .75) / (n + .5));
        double dp = 0;
        for (int it = 0; it < 100; ++it)
        {
            double p0 = 1;
            double p1 = t;
            for (int k = 2; k <= n; ++k)
            {
                const double p2 = ((2 * k - 1) * t * p1 - (k - 1) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            dp = n * (t * p1 - p0) / (t * t - 1);
            const double step = p1 / dp;
            t -= step;
            if (std::abs(step) < 1e-16)
                break;
        }
        x[i] = t;
        w[i] = 2 / ((1 - t * t) * dp * dp);
    }
}

double legendre(int l, double t)
{
    switch (l)
    {
    case 0:
        return 1;
    case 1:
        return t;
    case 2:
        return (3 * t * t - 1) / 2;
    default:
        return t * (5 * t * t - 3) / 2;
    }
}
} // namespace

TEST(ProjectorHarmonics, RealSolidHarmonicIsOrthonormalOnTheUnitSphere)
{
    // 12 Legendre × 16 azimuth nodes integrate every product of two l ≤ 3
    // harmonics (degree ≤ 6) exactly.
    std::vector<double> t;
    std::vector<double> w;
    gauss_legendre(12, t, w);
    constexpr int azimuths = 16;
    std::array<std::array<double, 16>, 16> gram{};
    for (int i = 0; i < 12; ++i)
    {
        for (int j = 0; j < azimuths; ++j)
        {
            const double phi = 2 * pi * j / azimuths;
            const double s = std::sqrt(1 - t[i] * t[i]);
            const double x = s * std::cos(phi);
            const double y = s * std::sin(phi);
            const double z = t[i];
            const double weight = w[i] * 2 * pi / azimuths;
            std::array<double, 16> h{};
            for (int l = 0, a = 0; l <= 3; ++l)
            {
                for (int m = 0; m <= 2 * l; ++m, ++a)
                    h[a] = real_solid_harmonic(l, m, x, y, z).value;
            }
            for (int a = 0; a < 16; ++a)
            {
                for (int b = 0; b < 16; ++b)
                    gram[a][b] += weight * h[a] * h[b];
            }
        }
    }
    for (int a = 0; a < 16; ++a)
    {
        for (int b = 0; b < 16; ++b)
            EXPECT_NEAR(gram[a][b], a == b ? 1 : 0, 1e-13) << "a=" << a << " b=" << b;
    }
}

TEST(ProjectorHarmonics, RealSolidHarmonicSatisfiesAdditionTheorem)
{
    // Σ_m h_lm(a) h_lm(b) = (2l+1)/(4π) |a|^l |b|^l P_l(â·b̂): fixes the
    // shell up to an orthogonal transformation, whatever the m ordering.
    const std::array<std::array<double, 3>, 3> vectors{{{.3, -.2, .4}, {1.1, .4, -.7}, {-.6, .9, .25}}};
    for (const auto& a : vectors)
    {
        for (const auto& b : vectors)
        {
            const double na = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
            const double nb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
            const double cosine = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb);
            for (int l = 0; l <= 3; ++l)
            {
                double sum = 0;
                for (int m = 0; m <= 2 * l; ++m)
                {
                    sum += real_solid_harmonic(l, m, a[0], a[1], a[2]).value *
                           real_solid_harmonic(l, m, b[0], b[1], b[2]).value;
                }
                const double want = (2 * l + 1) / (4 * pi) * std::pow(na * nb, l) * legendre(l, cosine);
                EXPECT_NEAR(sum, want, 1e-14) << "l=" << l;
            }
        }
    }
}

TEST(ProjectorHarmonics, RealSolidHarmonicGradientMatchesFiniteDifference)
{
    const std::array<double, 3> q{.37, -.81, .52};
    constexpr double h = 1e-4;
    for (int l = 0; l <= 3; ++l)
    {
        for (int m = 0; m <= 2 * l; ++m)
        {
            const auto got = real_solid_harmonic(l, m, q[0], q[1], q[2]);
            for (int k = 0; k < 3; ++k)
            {
                auto plus = q;
                auto minus = q;
                plus[k] += h;
                minus[k] -= h;
                // Central difference is exact for a cubic up to h²·∂³h/6.
                const double fd = (real_solid_harmonic(l, m, plus[0], plus[1], plus[2]).value -
                                   real_solid_harmonic(l, m, minus[0], minus[1], minus[2]).value) /
                                  (2 * h);
                EXPECT_NEAR(got.gradient[k], fd, 1e-8) << "l=" << l << " m=" << m << " k=" << k;
            }
        }
    }
}

TEST(ProjectorHarmonics, RealSolidHarmonicRejectsUnsupportedComponents)
{
    EXPECT_THROW(real_solid_harmonic(4, 0, 1, 0, 0), std::invalid_argument);
    EXPECT_THROW(real_solid_harmonic(-1, 0, 1, 0, 0), std::invalid_argument);
    EXPECT_THROW(real_solid_harmonic(3, 7, 1, 0, 0), std::invalid_argument);
    EXPECT_THROW(real_solid_harmonic(2, -1, 1, 0, 0), std::invalid_argument);
}

TEST(ProjectorHarmonics, RealSphericalHarmonicDividesSolidHarmonicByRadius)
{
    const double x = .3;
    const double y = -.4;
    const double z = 1.2;
    const double r = std::sqrt(x * x + y * y + z * z);
    for (int l = 0; l <= 3; ++l)
    {
        for (int m = 0; m <= 2 * l; ++m)
        {
            EXPECT_NEAR(real_spherical_harmonic(l, m, x, y, z, r),
                        real_solid_harmonic(l, m, x, y, z).value / std::pow(r, l), 1e-15);
            EXPECT_EQ(real_spherical_harmonic(l, m, 0, 0, 0, 0), l == 0 ? real_solid_harmonic(0, 0, 0, 0, 0).value : 0);
        }
    }
}

TEST(ProjectorHarmonics, MinusIPowerMatchesRepeatedMultiplication)
{
    for (int l = 0; l <= 3; ++l)
    {
        const auto got = minus_i_power(l);
        const auto want = atv_test::planewave::minus_i_power(l);
        EXPECT_EQ(got.re, want.real());
        EXPECT_EQ(got.im, want.imag());
    }
    EXPECT_THROW(minus_i_power(4), std::invalid_argument);
}
