/// @file tests/cuda/dynamics/test_fix_langevin.cu
/// @brief Unit tests of `cuda::md::FixLangevin` (cuda/dynamics/fix_langevin.cuh):
///        the tagged Philox random force (keyed by tag, unit normal,
///        independent of Brownian's and InitVelocity's draws and of its own
///        force initialisation), the force-only role it reports, and the drag
///        of one MD step against the CPU class.
#include <array>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/dynamics/fix_langevin.cuh"
#include "atomiverse/cuda/dynamics/init.cuh"
#include "atomiverse/cuda/frame/force_codec.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "cuda/dynamics/md_parity_helpers.h"
#include "cuda/dynamics/noise_helpers.h"
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>

using namespace ATV;
using atv_test::dynamics::StreamDeviceInput;

TEST(FixLangevin, LaunchNoiseFollowsFullWidthTagNotRowOrder) {
    atv_test::dynamics::expect_noise_independent_of_row_order(
        /*langevin=*/true);
}

TEST(FixLangevin,
     LaunchNoiseIsUnitNormalAndIndependentAcrossAxesStepsSeedsAndTags) {
    atv_test::dynamics::expect_unit_normal_independent_noise(
        /*langevin=*/true);
}

TEST(FixLangevin, LaunchNoiseIsUncorrelatedWithBrownianAtSameSeedAndStep) {
    atv_test::dynamics::expect_noise_uncorrelated_between_components();
}

TEST(FixLangevin, LaunchNoiseIsUncorrelatedWithInitVelocitySamples) {
    constexpr int n = 8195;
    constexpr double T = 300;
    cpu::Frame host(n);
    for (int i = 0; i < n; ++i) {
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_tag)[i] = i;
    }
    host.rebuild_tag_index(0, n);
    StreamDeviceInput input(host);
    ATV::cuda::md::InitVelocity initialize(T, 42);
    initialize.build({input.context, input.frame});
    ATV::cuda::md::FixLangevin thermostat(T, T, 1, 1, 42);
    thermostat.launch(
        {input.context, input.frame, slot_of(md::Phase::post_force), 0});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, host);
    const double sigma_v =
        std::sqrt(units::UnitSystem::lj().boltzmann_constant() * T
                  / units::UnitSystem::lj().kinetic_energy.scale());
    const double sigma_f = std::sqrt(2.0) * sigma_v
                           / units::UnitSystem::lj().velocity_impulse.scale();
    double cross[3] = {};
    for (int i = 0; i < n; ++i) {
        const double v[3] = {host.span(kAtom_vx)[i], host.span(kAtom_vy)[i],
                             host.span(kAtom_vz)[i]};
        const double f[3] = {host.span(kAtom_fx)[i], host.span(kAtom_fy)[i],
                             host.span(kAtom_fz)[i]};
        for (int d = 0; d < 3; ++d)
            cross[d] +=
                (v[d] / sigma_v)
                * ((f[d]
                    + v[d] / units::UnitSystem::lj().velocity_impulse.scale())
                   / sigma_f);
    }
    for (double value : cross)
        EXPECT_NEAR(value / n, 0, 0.06);
}

TEST(FixLangevin, InitializeForcesDrawsNoiseIndependentOfFirstLaunch) {
    constexpr int n = 8195;
    cpu::Frame host(n);
    for (int i = 0; i < n; ++i) {
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_tag)[i] = (std::int64_t(1) << 40) + i;
    }
    StreamDeviceInput input(host);
    ATV::cuda::md::FixLangevin thermostat(300, 300, 1, 1, 42);
    ATV::cuda::ZeroForces zero;
    const int phase = slot_of(md::Phase::post_force);
    thermostat.initialize_forces({input.context, input.frame, phase, 0, true});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, host);
    std::vector<double> initial(n);
    for (int i = 0; i < n; ++i)
        initial[i] = host.span(kAtom_fx)[i];
    zero.launch({input.context, input.frame, phase, 0});
    thermostat.launch({input.context, input.frame, phase, 0});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, host);
    double dot = 0, a2 = 0, b2 = 0;
    for (int i = 0; i < n; ++i) {
        const double b = host.span(kAtom_fx)[i];
        dot += initial[i] * b;
        a2 += initial[i] * initial[i];
        b2 += b * b;
    }
    EXPECT_LT(std::abs(dot / std::sqrt(a2 * b2)), 0.05);
}

TEST(FixLangevin, ProvidesForceReturnsTrue) {
    ATV::cuda::md::FixLangevin langevin{300.0, 300.0, 100.0, 1.0, 1};
    EXPECT_TRUE(langevin.provides_force());
}

TEST(FixLangevin, ProvidesEnergyReturnsFalse) {
    ATV::cuda::md::FixLangevin langevin{300.0, 300.0, 100.0, 1.0, 1};
    EXPECT_FALSE(langevin.provides_energy());
}

TEST(FixLangevin, LaunchDragMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("LangevinDrag");
}

TEST(FixLangevin, BeforeLaunchUsesCompletedOuterStepForRespaRamp) {
    cpu::Frame host(1);
    StreamDeviceInput input(host);
    const md::Respa schedule({2, 3});
    input.context.md.respa = &schedule;
    input.context.md.respa_level = schedule.outermost();
    ATV::cuda::md::FixLangevin thermostat(100, 300, 20, 1, 42);
    EXPECT_TRUE(thermostat.supports_respa());
    thermostat.set_run_span(7, 11);
    thermostat.before_launch({input.context, input.frame, 0, 7, true});
    EXPECT_EQ(thermostat.T_target(), 100);
    thermostat.before_launch({input.context, input.frame, 0, 7});
    EXPECT_EQ(thermostat.T_target(), 150);
    thermostat.before_launch({input.context, input.frame, 0, 10});
    EXPECT_EQ(thermostat.T_target(), 300);
}

TEST(FixLangevin, BeforeLaunchMatchesCpuAcrossVerletRampAndRestart) {
    cpu::Frame host(1);
    host.span(kAtom_tag)[0] = 1;
    host.span(kAtom_mass)[0] = 1;
    StreamDeviceInput input(host);
    cpu::Context context;
    cpu::md::FixLangevin reference(100, 300, 20, 1, 42);
    ATV::cuda::md::FixLangevin thermostat(100, 300, 20, 1, 42);
    reference.set_run_span(7, 11);
    thermostat.set_run_span(7, 11);
    const int phase = slot_of(md::Phase::post_force);
    for (BigInt step = 7; step <= 10; ++step) {
        // Repreparing the force at a chunk boundary must not advance the ramp.
        for (bool setup : {true, false}) {
            context.exec.initializing_forces = setup;
            reference.launch({context, host, phase, step});
            thermostat.before_launch(
                {input.context, input.frame, phase, step, setup});
            EXPECT_EQ(thermostat.T_target(), reference.T_target());
            EXPECT_EQ(thermostat.T_target(), 100 + 50 * (step - 7 + !setup));
        }
    }
}

TEST(FixLangevin, LaunchRejectsMisplacedRespaKicks) {
    cpu::Frame host(1);
    StreamDeviceInput input(host);
    auto& context = input.context;
    auto& frame = input.frame;
    const ATV::md::Respa schedule({2, 3});
    context.md.respa = &schedule;
    ATV::cuda::md::FixLangevin thermostat{100, 300, 20, 1, 42};
    context.md.respa_level = 0;
    const int post = ATV::slot_of(ATV::md::Phase::post_force);
    EXPECT_THROW(thermostat.launch({context, frame, post, 0}),
                 std::invalid_argument);
    context.md.respa_level = schedule.outermost();
    const int pre = ATV::slot_of(ATV::md::Phase::pre_force);
    EXPECT_THROW(thermostat.launch({context, frame, pre, 0}),
                 std::invalid_argument);
}

static void checkCoolingAtDeviceRampEnd(bool respa) {
    cpu::Frame host(1);
    host.span(kAtom_tag)[0] = 1;
    host.span(kAtom_mass)[0] = 2;
    host.span(kAtom_vx)[0] = 1;
    host.span(kAtom_vy)[0] = -2;
    host.span(kAtom_vz)[0] = 3;
    const md::Respa schedule({2, 3});
    const int phase = slot_of(md::Phase::post_force);
    thrust::device_vector<long long> step(1, 10);
    StreamDeviceInput input(host);
    cpu::Context context;
    if (respa) {
        input.context.md.respa = &schedule;
        input.context.md.respa_level = schedule.outermost();

        context.md.respa = &schedule;
        context.md.respa_level = schedule.outermost();
    }
    input.context.device_step = step.data().get();
    cpu::md::FixLangevin reference(100, 0, 4, 1, 42);
    ATV::cuda::md::FixLangevin thermostat(100, 0, 4, 1, 42);
    // Cooling ends with pure drag. The captured host step is deliberately stale.
    reference.set_run_span(7, 11).launch({context, host, phase, 10});
    thermostat.set_run_span(7, 11).launch(
        {input.context, input.frame, phase, 7});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    cpu::Frame actual(1);
    ATV::cuda::to_cpu(input.frame, actual);
    ASSERT_EQ(reference.T_target(), 0);
    const std::array<double, 3> drag{-0.5, 1., -1.5};
    int axis = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
        const double expected = drag[axis++];
        EXPECT_EQ(host.span(key)[0], expected);
        ATV::cuda::fixed_t stored;
        ASSERT_TRUE(
            ATV::cuda::encode_force(ATV::cuda::mixed_t(expected), stored));
        EXPECT_EQ(actual.span(key)[0], ATV::cuda::decode_force<double>(stored));
    }
}

TEST(FixLangevin, LaunchRespaCoolingMatchesCpuAtDeviceRampEnd) {
    checkCoolingAtDeviceRampEnd(true);
}

TEST(FixLangevin, LaunchVerletCoolingMatchesCpuAtDeviceRampEnd) {
    checkCoolingAtDeviceRampEnd(false);
}

TEST(FixLangevin, InitializeForcesReplaysPreviousRespaDrawOnRepreparation) {
    cpu::Frame host(1);
    host.span(kAtom_tag)[0] = 1;
    host.span(kAtom_mass)[0] = 1;
    StreamDeviceInput input(host);
    const md::Respa schedule({4});
    input.context.md.respa = &schedule;
    input.context.md.respa_level = schedule.outermost();
    const int phase = slot_of(md::Phase::post_force);
    ATV::cuda::md::FixLangevin thermostat(100, 300, 20, 1, 42);
    thermostat.set_run_span(0, 12);
    thermostat.launch({input.context, input.frame, phase, 6});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, host);
    ATV::cuda::ZeroForces zero;
    zero.launch({input.context, input.frame, phase, 7});
    thermostat.initialize_forces({input.context, input.frame, phase, 7, true});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    cpu::Frame actual(1);
    ATV::cuda::to_cpu(input.frame, actual);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        EXPECT_EQ(actual.span(key)[0], host.span(key)[0]);
}

TEST(FixLangevin, LaunchRespaSelectsEachTaggedDrawFromDeviceStep) {
    cpu::Frame host(1);
    // Match the first tag and unit noise amplitude in sample_noise.
    host.span(kAtom_tag)[0] = std::int64_t(1) << 40;
    host.span(kAtom_mass)[0] = 1;
    StreamDeviceInput input(host);
    const md::Respa schedule({2, 3});
    input.context.md.respa = &schedule;
    input.context.md.respa_level = schedule.outermost();
    thrust::device_vector<long long> step(1);
    input.context.device_step = step.data().get();
    const int phase = slot_of(md::Phase::post_force);
    ATV::cuda::md::FixLangevin thermostat(.5, .5, 1, 1, 42);
    ATV::cuda::ZeroForces zero;
    std::set<std::array<double, 3>> draws;
    for (int completed = 0; completed <= 12; ++completed) {
        SCOPED_TRACE(completed);
        const auto expected =
            atv_test::dynamics::sample_noise(true, completed - 1, false);
        for (bool setup : {true, false}) {
            if (!setup && !completed)
                continue;
            step[0] = setup ? 99 : completed - 1;
            zero.launch({input.context, input.frame, phase, completed});
            if (setup)
                thermostat.initialize_forces(
                    {input.context, input.frame, phase, completed, true});
            else
                thermostat.launch({input.context, input.frame, phase, 0});
            ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
            ATV::cuda::to_cpu(input.frame, host);
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                EXPECT_EQ(host.span(key)[0], expected[axis++][0]);
        }
        // Both paths share the Philox kernel. At constant unit amplitude,
        // each completed step must also give a distinct force triple.
        const std::array<double, 3> draw{host.span(kAtom_fx)[0],
                                         host.span(kAtom_fy)[0],
                                         host.span(kAtom_fz)[0]};
        EXPECT_TRUE(draws.insert(draw).second) << "repeated tagged draw";
    }
}
