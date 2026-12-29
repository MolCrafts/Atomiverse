/// @file tests/electronic/test_vwn5_endpoint.cpp
/// @brief Unit tests of electronic/vwn5_endpoint.h: the VWN5 Padé channel
///        derivatives, the spin blend and its empty-channel slope, the
///        projected density, and the signed LSDA continuation, each against
///        closed forms or central differences of the same energy.

#include <cmath>
#include <utility>

#include <gtest/gtest.h>

#ifdef ATV_HAS_HF
#include "../cpu/xc/oracle/cam_extremes.h"
#include "../cpu/xc/oracle/libxc_parity_helpers.h"
#include <xsimd/xsimd.hpp>
#endif
#include "atomiverse/electronic/vwn5_endpoint.h"

using namespace ATV::electronic::internal;

namespace
{
// Correlation energy per volume (ra + rb) ε_c of the LSDA spin blend.
double correlation_energy(double ra, double rb)
{
    double alpha = 0;
    double beta = 0;
    return (ra + rb) * VwnSpin::correlation<true>(ra, rb, alpha, beta);
}
// Polarization blend at ζ, built as `correlation` builds it.
VwnSpin blend(double zeta)
{
    VwnSpin spin{zeta, 0, 0, kSpinInterpolationCurvature};
    spin_interpolation(1 + zeta, 1 - zeta, std::cbrt(1 + zeta), std::cbrt(1 - zeta), spin.fz, spin.dfz);
    return spin;
}
} // namespace

// ── VwnChannel ────────────────────────────────────────────────────────────

TEST(VwnChannel, RadialMatchesFiniteDifferenceOfEnergy)
{
    for (const auto& channel : {kVwnPara, kVwnFerro, kVwnStiffness})
    {
        for (double x : {0.2, 1.0, 3.5})
        {
            const double h = 1e-5;
            const double fd = (channel.energy(x + h) - channel.energy(x - h)) / (2 * h);
            EXPECT_NEAR(channel.radial(x), fd, 1e-9) << "x=" << x;
        }
    }
}

TEST(VwnChannel, CurvatureMatchesFiniteDifferenceOfRadial)
{
    for (const auto& channel : {kVwnPara, kVwnFerro, kVwnStiffness})
    {
        for (double x : {0.2, 1.0, 3.5})
        {
            const double h = 1e-5;
            const double fd = (channel.radial(x + h) - channel.radial(x - h)) / (2 * h);
            EXPECT_NEAR(channel.curvature(x), fd, 1e-8) << "x=" << x;
        }
    }
}

// ── VwnSpin ───────────────────────────────────────────────────────────────

TEST(VwnSpin, CorrelationPotentialsMatchFiniteDifference)
{
    for (const auto& [ra, rb] : {std::pair{0.03, 0.01}, std::pair{0.2, 0.19}, std::pair{1e-3, 4e-3}})
    {
        double alpha = 0;
        double beta = 0;
        VwnSpin::correlation<true>(ra, rb, alpha, beta);
        const double h = 1e-6 * (ra + rb);
        EXPECT_NEAR(alpha, (correlation_energy(ra + h, rb) - correlation_energy(ra - h, rb)) / (2 * h), 1e-8);
        EXPECT_NEAR(beta, (correlation_energy(ra, rb + h) - correlation_energy(ra, rb - h)) / (2 * h), 1e-8);
    }
}

TEST(VwnSpin, InterpolateReturnsChannelsAtFullAndZeroPolarization)
{
    const VwnSpin::Channels values{-0.06, -0.03, -0.02};
    EXPECT_DOUBLE_EQ(blend(0).interpolate(values), values.para);
    EXPECT_NEAR(blend(1).interpolate(values), values.ferro, 1e-15);
}

TEST(VwnSpin, AngularDerivativeMatchesFiniteDifference)
{
    const VwnSpin::Channels values{-0.06, -0.03, -0.02};
    for (double zeta : {-0.6, 0.1, 0.7})
    {
        const double h = 1e-6;
        const double fd = (blend(zeta + h).interpolate(values) - blend(zeta - h).interpolate(values)) / (2 * h);
        EXPECT_NEAR(blend(zeta).angular_derivative(values), fd, 1e-9);
    }
}

// The slope output of `correlation` at an empty beta channel is
// `minority_slope`: ∂v_c^β(ρ_α, 0)/∂ρ_α.
TEST(VwnSpin, MinoritySlopeMatchesFiniteDifferenceOfMinorityPotential)
{
    for (double ra : {1e-4, 0.02, 0.9})
    {
        double alpha = 0;
        double beta = 0;
        double slope = 0;
        VwnSpin::correlation<true>(ra, 0.0, alpha, beta, &slope);
        const auto minority = [](double density) {
            double a = 0;
            double b = 0;
            VwnSpin::correlation<true>(density, 0.0, a, b);
            return b;
        };
        const double h = 1e-5 * ra;
        const double fd = (minority(ra + h) - minority(ra - h)) / (2 * h);
        EXPECT_NEAR(slope, fd, 1e-7 * std::fmax(1.0, std::abs(fd))) << "ra=" << ra;
    }
}

// ── ProjectedSpinDensity ──────────────────────────────────────────────────

TEST(ProjectedSpinDensity, ConstructorProjectsNegativeChannels)
{
    const ProjectedSpinDensity density(0.3, -0.1);
    EXPECT_EQ(density.alpha, 0.3);
    EXPECT_EQ(density.beta, 0.0);
    EXPECT_EQ(density.total(), 0.3);
}

TEST(ProjectedSpinDensity, VacuumBelowCutoffOfProjectedTotal)
{
    EXPECT_TRUE(ProjectedSpinDensity(0.5e-12, 0.4e-12).vacuum());
    EXPECT_TRUE(ProjectedSpinDensity(-1.0, 0.9e-12).vacuum());
    EXPECT_FALSE(ProjectedSpinDensity(1e-12, -1.0).vacuum());
}

// ── free functions ────────────────────────────────────────────────────────

TEST(Vwn5Endpoint, SpinInterpolationMatchesClosedFormAndDerivative)
{
    const auto f = [](double zeta) { return blend(zeta).fz; };
    EXPECT_EQ(f(0), 0.0);
    EXPECT_NEAR(f(1), 1.0, 1e-15);
    for (double zeta : {-0.5, 0.3, 0.8})
    {
        const double closed =
            (std::pow(1 + zeta, 4.0 / 3.0) + std::pow(1 - zeta, 4.0 / 3.0) - 2) / (2 * (std::cbrt(2.0) - 1));
        EXPECT_NEAR(f(zeta), closed, 1e-14);
        const double h = 1e-6;
        EXPECT_NEAR(blend(zeta).dfz, (f(zeta + h) - f(zeta - h)) / (2 * h), 1e-9);
    }
}

TEST(Vwn5Endpoint, SignedLsdaPointMatchesFiniteDifferenceOfPopulatedEnergy)
{
    const double ra = 0.04;
    const double rb = 0.015;
    const double h = 1e-7;
    const auto point = signed_lsda_point(ra, rb);
    const auto energy = [](double a, double b) { return signed_lsda_point(a, b).energy_density; };
    EXPECT_NEAR(point.vrho_alpha, (energy(ra + h, rb) - energy(ra - h, rb)) / (2 * h), 1e-7);
    EXPECT_NEAR(point.vrho_beta, (energy(ra, rb + h) - energy(ra, rb - h)) / (2 * h), 1e-7);
}

TEST(Vwn5Endpoint, SignedLsdaPointContinuesBoundaryLinearlyInEitherChannel)
{
    constexpr double majority = 0.04;
    constexpr double minority = -0.003;
    constexpr double step = 1e-6;
    const auto boundary = signed_lsda_point(majority, 0.0);
    const auto point = signed_lsda_point(majority, minority);
    EXPECT_NEAR(point.energy_density, boundary.energy_density + minority * boundary.vrho_beta, 1e-15);
    EXPECT_EQ(point.vrho_beta, boundary.vrho_beta);
    const auto plus = signed_lsda_point(majority + step, minority);
    const auto minus = signed_lsda_point(majority - step, minority);
    EXPECT_NEAR(point.vrho_alpha, (plus.energy_density - minus.energy_density) / (2 * step), 1e-8);
    // Swapping the channels swaps the potentials.
    const auto swapped = signed_lsda_point(minority, majority);
    EXPECT_EQ(swapped.energy_density, point.energy_density);
    EXPECT_EQ(swapped.vrho_alpha, point.vrho_beta);
    EXPECT_EQ(swapped.vrho_beta, point.vrho_alpha);
}

#ifdef ATV_HAS_HF
TEST(VwnSpinBlend, CorrelationMatchesInteriorPins)
{
    // PySCF 2.15.1 / LibXC 7.2.2 LDA_C_VWN, both spin channels populated.
    using Batch = xsimd::batch<double>;
    constexpr std::array indices{0, 1, 2, 3, 4, 5, 6, 10};
    for (std::size_t i = 0; i < indices.size(); i += Batch::size)
    {
        std::array<double, Batch::size> a;
        std::array<double, Batch::size> b;
        for (std::size_t j = 0; j < Batch::size; ++j)
        {
            const auto& p = cam_extremes::points[indices[(i + j) % indices.size()]];
            a[j] = p.input[0];
            b[j] = p.input[1];
        }
        Batch va;
        Batch vb;
        const auto ec = VwnSpinBlend<Batch>::correlation<true>(Batch::load_unaligned(a.data()),
                                                               Batch::load_unaligned(b.data()), va, vb);
        for (std::size_t j = 0; j < Batch::size; ++j)
        {
            const auto& p = cam_extremes::points[indices[(i + j) % indices.size()]];
            ATV::cpu::xc::XCOutput v{};
            v.energy_density = (a[j] + b[j]) * ec.get(j);
            v.vrho_alpha = va.get(j);
            v.vrho_beta = vb.get(j);
            atv_test::xc::compare_pin(v, p.vwn, "vwn", a[j] + b[j]);
        }
    }
}

TEST(VwnSpin, CorrelationMatchesPolarizedPins)
{
    for (const auto& p : cam_extremes::points)
    {
        const auto& [a, b, aa, ab, bb] = p.input;
        SCOPED_TRACE(::testing::PrintToString(p.input));
        ATV::cpu::xc::XCOutput v{};
        v.energy_density = (a + b) * VwnSpin::correlation<false>(a, b, v.vrho_alpha, v.vrho_beta);
        atv_test::xc::compare_pin(v, p.vwn, "vwn", a + b);
    }
}
#endif
