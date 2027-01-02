/// @file tests/cuda/dynamics/test_langevin_middle.cu
/// @brief Unit tests of `cuda::md::LangevinMiddle`: the drift, the velocity update
///        and the kick of one launch against their closed forms, and the noise.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cuda/dynamics/langevin_middle.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "cuda/dynamics/noise_helpers.h"

using namespace ATV;
using atv_test::dynamics::StreamDeviceInput;

namespace
{
constexpr double kDt = 0.01;
constexpr double kDamp = 0.05;
constexpr double kTolerance = sizeof(cuda::mixed_t) == 8 ? 1e-12 : 2e-6;

cpu::Frame atoms(int n, double mass, double velocity)
{
    cpu::Frame host(n);
    for (int i = 0; i < n; ++i)
    {
        host.span(kAtom_mass)[i] = mass;
        host.span(kAtom_tag)[i] = (static_cast<std::int64_t>(1) << 40) + i;
        host.span(kAtom_x)[i] = 5;
        host.span(kAtom_vx)[i] = velocity;
    }
    host.box = cpu::Box::cubic(100);
    host.rebuild_tag_index(0, n);
    return host;
}

/// One launch with the force `fx` on the first atom.
cpu::Frame launch(cpu::Frame host, cuda::md::LangevinMiddle middle, md::Phase phase, int step = 0, double fx = 0)
{
    StreamDeviceInput input(host);
    cuda::fixed_t encoded{};
    EXPECT_TRUE(cuda::encode_force(fx, encoded));
    ATV_CUDA_CHECK(cudaMemcpy(input.frame.atoms.fx, &encoded, sizeof(encoded), cudaMemcpyHostToDevice));
    middle.launch({input.context, input.frame, slot_of(phase), step});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    cuda::to_cpu(input.frame, host);
    return host;
}
} // namespace

TEST(LangevinMiddle, ConstructorRejectsValuesOutsideTheirRange)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(cuda::md::LangevinMiddle(0, 300, 1, 1), std::invalid_argument);
    EXPECT_THROW(cuda::md::LangevinMiddle(1, -1, 1, 1), std::invalid_argument);
    EXPECT_THROW(cuda::md::LangevinMiddle(1, 300, 0, 1), std::invalid_argument);
    EXPECT_THROW(cuda::md::LangevinMiddle(nan, 300, 1, 1), std::invalid_argument);
    EXPECT_THROW(cuda::md::LangevinMiddle(1, 300, nan, 1), std::invalid_argument);
}

TEST(LangevinMiddle, LaunchDriftsHalfAStepOnEachSideOfTheDamping)
{
    // No noise at T = 0.
    const auto f = launch(atoms(1, 2, 4), {kDt, 0, kDamp, 7}, md::Phase::initial_integrate);
    const double damped = 4 * std::exp(-kDt / kDamp);
    EXPECT_NEAR(f.span(kAtom_vx)[0], damped, 4 * kTolerance);
    EXPECT_NEAR(f.span(kAtom_x)[0], 5 + 0.5 * kDt * (4 + damped), 5 * kTolerance);
}

TEST(LangevinMiddle, LaunchKicksAFullStepAtFinalIntegrate)
{
    const auto f = launch(atoms(1, 2, 4), {kDt, 300, kDamp, 7}, md::Phase::final_integrate, 0, 3);
    EXPECT_NEAR(f.span(kAtom_vx)[0], 4 + kDt * 3 / 2 * units::UnitSystem::lj().velocity_impulse.scale(),
                4 * kTolerance);
    EXPECT_EQ(f.span(kAtom_x)[0], 5);
}

TEST(LangevinMiddle, LaunchNoiseHasTheVarianceOfTheBathAndChangesWithStepAndSeed)
{
    constexpr int n = 8195;
    constexpr double T = 1.5;
    constexpr double m = 2;
    const auto& lj = units::UnitSystem::lj();
    const double sigma =
        std::sqrt(-std::expm1(-2 * kDt / kDamp) * lj.boltzmann_constant() * T / (m * lj.kinetic_energy.scale()));
    auto draw = [&](unsigned seed, int step) {
        return launch(atoms(n, m, 0), {kDt, T, kDamp, seed}, md::Phase::initial_integrate, step);
    };
    const auto a = draw(1, 0);
    const auto b = draw(1, 1);
    const auto c = draw(2, 0);
    double mean = 0;
    double square = 0;
    double xy = 0;
    double steps = 0;
    double seeds = 0;
    for (int i = 0; i < n; ++i)
    {
        const double g = a.span(kAtom_vx)[i] / sigma;
        mean += g / n;
        square += g * g / n;
        xy += g * a.span(kAtom_vy)[i] / sigma / n;
        steps += g * b.span(kAtom_vx)[i] / sigma / n;
        seeds += g * c.span(kAtom_vx)[i] / sigma / n;
    }
    // Five standard errors: 5/sqrt(n) = 0.055, and sqrt(2) times that for the square.
    EXPECT_NEAR(mean, 0, 0.055);
    EXPECT_NEAR(square, 1, 0.078);
    EXPECT_NEAR(xy, 0, 0.055);
    EXPECT_NEAR(steps, 0, 0.055);
    EXPECT_NEAR(seeds, 0, 0.055);
}
