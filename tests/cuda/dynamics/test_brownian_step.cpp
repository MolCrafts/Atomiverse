/// @file tests/cuda/dynamics/test_brownian_step.cpp
/// @brief Host unit tests of the overdamped-step functions of
///        cuda/dynamics/brownian_step.h, which the CUDA kernel calls per
///        coordinate: mobility, noise amplitude, the finite-force guard,
///        the displacement and the periodic wrap.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/dynamics/brownian_step.h"

using namespace ATV;

TEST(BrownianStep, BrownianMobilityIsDiffusionOverThermalEnergy) {
    const double D = 0.02;
    const double temperature = 300.0;
    const double mobility = cuda::md::brownian_mobility(D, temperature, 1.0);
    EXPECT_DOUBLE_EQ(
        mobility,
        D / (units::UnitSystem::lj().boltzmann_constant() * temperature));
}

TEST(BrownianStep, BrownianNoiseAmplitudeIsRootOfTwoDiffusionTimestep) {
    const double D = 0.02;
    const double dt = 0.5;
    const double noise = cuda::md::brownian_noise_amplitude(D, dt);
    EXPECT_DOUBLE_EQ(noise, std::sqrt(2.0 * D * dt));
}

TEST(BrownianStep, BrownianForcesFiniteRejectsNanAndInfinity) {
    EXPECT_FALSE(cuda::md::brownian_forces_finite(
        std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0));
    EXPECT_FALSE(cuda::md::brownian_forces_finite(
        0.0, std::numeric_limits<double>::infinity(), 0.0));
}

TEST(BrownianStep, BrownianAdvanceDriftsByMobilityForceTimestep) {
    const double dt = 0.5;
    const double force = 0.1;
    const double mobility = cuda::md::brownian_mobility(0.02, 300.0, 1.0);
    const double noise = cuda::md::brownian_noise_amplitude(0.02, dt);
    const double x =
        cuda::md::brownian_advance(1.25, force, true, mobility, dt, noise, 0.0);
    EXPECT_DOUBLE_EQ(x, 1.25 + mobility * force * dt);
}

TEST(BrownianStep, BrownianAdvanceSkipsDriftOfNonfiniteForce) {
    const double mobility = cuda::md::brownian_mobility(0.02, 300.0, 1.0);
    const double noise = cuda::md::brownian_noise_amplitude(0.02, 0.5);
    const double x = cuda::md::brownian_advance(
        1.25, std::numeric_limits<double>::quiet_NaN(), false, mobility, 0.5,
        noise, 0.0);
    EXPECT_DOUBLE_EQ(x, 1.25);
}

TEST(BrownianStep, BrownianAdvanceGivesFreeParticleVariance) {
    const double D = 0.01;
    const double dt = 1.0;
    const double mobility = cuda::md::brownian_mobility(D, 300.0, 1.0);
    const double noise = cuda::md::brownian_noise_amplitude(D, dt);
    std::mt19937_64 rng(42);
    std::normal_distribution<double> normal(0.0, 1.0);
    const int n = 20000;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        const double x = cuda::md::brownian_advance(0.0, 0.0, true, mobility,
                                                    dt, noise, normal(rng));
        acc += x * x;
    }
    const double expect = 2.0 * D * dt;
    EXPECT_NEAR(acc / n, expect, 0.08 * expect);
}

TEST(BrownianStep, BrownianWrapFoldsIntoCellAndLeavesFreeSandbox) {
    EXPECT_DOUBLE_EQ(cuda::md::brownian_wrap(10.5, 10.0), 0.5);
    EXPECT_DOUBLE_EQ(cuda::md::brownian_wrap(-0.25, 10.0), 9.75);
    EXPECT_DOUBLE_EQ(cuda::md::brownian_wrap(10.0, 10.0), 0.0);
    EXPECT_DOUBLE_EQ(cuda::md::brownian_wrap(3.0, 1.0e6), 3.0);
    EXPECT_DOUBLE_EQ(cuda::md::brownian_wrap(3.0, 0.0), 3.0);
}

TEST(BrownianStep, BrownianShouldWrapNeedsOrthorhombicCellBelowSandboxSize) {
    EXPECT_TRUE(cuda::md::brownian_should_wrap(true, 20.0));
    EXPECT_FALSE(cuda::md::brownian_should_wrap(true, 1.0e6));
    EXPECT_FALSE(cuda::md::brownian_should_wrap(false, 20.0));
}
