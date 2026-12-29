/// @file tests/cuda/dynamics/noise_helpers.h
/// @brief Shared checks of the tagged Philox noise that `cuda::md::Brownian`
///        (displacement) and `cuda::md::FixLangevin` (random force) draw per
///        atom: keyed by the full-width tag (not the row), unit normal and
///        independent across axes, steps, seeds and neighbouring tags. Also
///        the stream-backed device input of the single-component tests.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/dynamics/brownian.cuh"
#include "atomiverse/cuda/dynamics/fix_langevin.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"

namespace atv_test::dynamics
{

using namespace ATV;

/// Component-author fixture: a nondefault stream, no Driver or integration
/// loop.
struct StreamDeviceInput
{
    ATV::cuda::Frame frame;
    ATV::cuda::Context context;
    cudaStream_t stream = nullptr;
    explicit StreamDeviceInput(const cpu::Frame& host) : frame(cpu::to_cuda(host))
    {
        ATV_CUDA_CHECK(cudaStreamCreate(&stream));
        context.stream = stream;
        context.md.n_dof_global = md::degrees_of_freedom(host.nlocal());
    }
    ~StreamDeviceInput()
    {
        cudaStreamSynchronize(stream);
        ATV::cuda::destroy(frame);
        cudaStreamDestroy(stream);
    }
    StreamDeviceInput(const StreamDeviceInput&) = delete;
    StreamDeviceInput& operator=(const StreamDeviceInput&) = delete;
};

inline constexpr int kNoiseRows = 8195; // partial final warp and block

/// @brief The noise one launch draws, indexed by tag order: Brownian
///        displacements (`langevin == false`) or FixLangevin forces, with
///        amplitudes equal to one in public units, so the output is N(0,1).
inline std::array<std::vector<double>, 3> sample_noise(bool langevin, int step, bool reversed, unsigned seed = 42)
{
    constexpr int n = kNoiseRows;
    cpu::Frame host(n);
    for (int i = 0; i < n; ++i)
    {
        const int tag_index = reversed ? n - 1 - i : i;
        // Adjacent identities share their low 32 bits. Truncating a tag
        // would give each pair identical noise and fail the correlation check.
        host.span(kAtom_tag)[i] = (static_cast<std::int64_t>(1) << 40) * (1 + tag_index % 2) + 7 * (tag_index / 2);
        host.span(kAtom_mass)[i] = 1;
    }
    host.rebuild_tag_index(0, n);
    StreamDeviceInput input(host);
    // Choose amplitudes equal to one in public units, so output is N(0,1).
    if (langevin)
    {
        const double T =
            units::UnitSystem::lj().kinetic_energy.scale() * units::UnitSystem::lj().velocity_impulse.scale() *
            units::UnitSystem::lj().velocity_impulse.scale() / (2 * units::UnitSystem::lj().boltzmann_constant());
        ATV::cuda::md::FixLangevin thermostat(T, T, 1, 1, seed);
        thermostat.launch({input.context, input.frame, slot_of(md::Phase::post_force), step});
    }
    else
    {
        ATV::cuda::md::Brownian brownian(1, 0.5, 300, seed);
        brownian.launch({input.context, input.frame, slot_of(md::Phase::initial_integrate), step});
    }
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, host);
    std::array<std::vector<double>, 3> result;
    for (auto& axis : result)
        axis.resize(n);
    const auto column = [&](auto force, auto position) {
        const auto copy = [n](const auto& span) { return std::vector<double>(span.data(), span.data() + n); };
        return langevin ? copy(host.span(force)) : copy(host.span(position));
    };
    const auto x = column(kAtom_fx, kAtom_x);
    const auto y = column(kAtom_fy, kAtom_y);
    const auto z = column(kAtom_fz, kAtom_z);
    for (int i = 0; i < n; ++i)
    {
        const int tag_index = reversed ? n - 1 - i : i;
        result[0][tag_index] = x[i];
        result[1][tag_index] = y[i];
        result[2][tag_index] = z[i];
    }
    return result;
}

/// @brief A permutation of the rows gives every tag the same noise, and the
///        full 64-bit tag (not its low 32 bits) keys it.
inline void expect_noise_independent_of_row_order(bool langevin)
{
    constexpr int n = kNoiseRows;
    const auto a = sample_noise(langevin, 7, false);
    const auto b = sample_noise(langevin, 7, true);
    for (int d = 0; d < 3; ++d)
    {
        for (int i = 0; i < n; ++i)
            EXPECT_DOUBLE_EQ(a[d][i], b[d][i]);
    }
}

/// @brief Zero mean, unit variance, and no correlation across axes, steps,
///        seeds or neighbouring tags.
inline void expect_unit_normal_independent_noise(bool langevin)
{
    constexpr int n = kNoiseRows;
    const auto a = sample_noise(langevin, 7, false);
    const auto next = sample_noise(langevin, 8, false);
    const auto other_seed = sample_noise(langevin, 7, false, 43);
    for (int d = 0; d < 3; ++d)
    {
        double sum = 0;
        double square = 0;
        double axes = 0;
        double steps = 0;
        double seeds = 0;
        double tags = 0;
        for (int i = 0; i < n; ++i)
        {
            ASSERT_TRUE(std::isfinite(a[d][i]));
            sum += a[d][i];
            square += a[d][i] * a[d][i];
            axes += a[d][i] * a[(d + 1) % 3][i];
            steps += a[d][i] * next[d][i];
            seeds += a[d][i] * other_seed[d][i];
            if (i % 2 == 0 && i + 1 < n)
                tags += a[d][i] * a[d][i + 1];
        }
        EXPECT_NEAR(sum / n, 0, 0.05);
        EXPECT_NEAR(square / n, 1, 0.08);
        EXPECT_NEAR(axes / n, 0, 0.06);
        EXPECT_NEAR(steps / n, 0, 0.06);
        EXPECT_NEAR(seeds / n, 0, 0.06);
        const int pairs = n / 2;
        EXPECT_NEAR(tags / pairs, 0, 0.08);
    }
}

/// @brief Brownian and FixLangevin at the same seed and step draw
///        uncorrelated noise.
inline void expect_noise_uncorrelated_between_components()
{
    constexpr int n = kNoiseRows;
    const bool langevin = false;
    const auto own = sample_noise(langevin, 0, false);
    const auto other = sample_noise(!langevin, 0, false);
    for (int d = 0; d < 3; ++d)
    {
        double cross = 0;
        for (int i = 0; i < n; ++i)
            cross += own[d][i] * other[d][i];
        EXPECT_NEAR(cross / n, 0, 0.06);
    }
}

} // namespace atv_test::dynamics
