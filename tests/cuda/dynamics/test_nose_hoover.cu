/// @file tests/cuda/dynamics/test_nose_hoover.cu
/// @brief Unit tests of `cuda::md::NoseHoover` (cuda/dynamics/nose_hoover.cuh):
///        the chain half step over every block, the integrator-pushed
///        timestep, parameter validation, a system without thermal degrees of
///        freedom, and one MD step against the CPU class.
#include <array>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/dynamics/nose_hoover.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "cuda/dynamics/md_parity_helpers.h"
#include "cuda/dynamics/noise_helpers.h"
#include "cuda/precision_helpers.h"

using namespace ATV;
using atv_test::dynamics::StreamDeviceInput;

TEST(NoseHoover, LaunchReducesEveryBlockBeforeScalingVelocities) {
    cpu::Frame host(259);
    double ke = 0;
    for (int i = 0; i < host.nlocal(); ++i) {
        host.span(kAtom_mass)[i] = 1;
        const double v = 0.001 * (1 + i % 5);
        host.span(kAtom_vx)[i] = v;
        ke += 0.5 * units::UnitSystem::lj().kinetic_energy.scale() * v * v;
    }
    const double T = 300, tau = 10, dt = 0.25;
    const double target = (3 * host.nlocal() - 3)
                          * units::UnitSystem::lj().boltzmann_constant() * T;
    const double xi = 0.5 * dt * (2 * ke - target) / (target * tau * tau);
    const double scale = std::exp(-0.5 * dt * xi);
    StreamDeviceInput input(host);
    ATV::cuda::md::NoseHoover thermostat(T, tau, dt);
    thermostat.build({input.context, input.frame});
    thermostat.launch({input.context, input.frame, 0, 0});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, host);
    thermostat.destroy({input.context, input.frame});
    // Upload, scale and storage round velocities below 0.0051.
    constexpr double tolerance =
        atv_test::tolerance<ATV::cuda::mixed_t>(1e-14, 3 * 0.0051);
    for (int i = 0; i < host.nlocal(); ++i)
        EXPECT_NEAR(host.span(kAtom_vx)[i], scale * 0.001 * (1 + i % 5),
                    tolerance);
}

// Same timestep rule as cpu::md::NoseHoover: the integrator's pushed dt, not
// the constructor's, sets the half step.
TEST(NoseHoover, SetTimestepOverridesConstructorTimestep) {
    cpu::Frame host(64);
    double ke = 0;
    for (int i = 0; i < host.nlocal(); ++i) {
        host.span(kAtom_mass)[i] = 2;
        const double v = 0.002 * (1 + i % 3);
        host.span(kAtom_vy)[i] = v;
        ke += 0.5 * units::UnitSystem::lj().kinetic_energy.scale() * 2 * v * v;
    }
    const double T = 50, tau = 20, dt = 0.5;
    const double target = (3 * host.nlocal() - 3)
                          * units::UnitSystem::lj().boltzmann_constant() * T;
    const double xi = 0.5 * dt * (2 * ke - target) / (target * tau * tau);
    const double scale = std::exp(-0.5 * dt * xi);
    StreamDeviceInput input(host);
    ATV::cuda::md::NoseHoover thermostat(T, tau, /*dt=*/7.0);
    ASSERT_NE(thermostat.as_timestep_consumer(), nullptr);
    EXPECT_FALSE(thermostat.timestep_required());
    thermostat.set_timestep(dt);
    thermostat.build({input.context, input.frame});
    thermostat.launch({input.context, input.frame, 0, 0});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, host);
    thermostat.destroy({input.context, input.frame});
    // Upload, thermostat scaling and storage round velocities below 0.007.
    const double tol =
        atv_test::tolerance<ATV::cuda::mixed_t>(1e-12, 4 * 0.007);
    for (int i = 0; i < host.nlocal(); ++i)
        EXPECT_NEAR(host.span(kAtom_vy)[i], scale * 0.002 * (1 + i % 3), tol);
}

TEST(NoseHoover, ConstructorRejectsNonPositiveParameters) {
    using ATV::cuda::md::NoseHoover;
    EXPECT_THROW(NoseHoover(0.0, 10.0, 1.0), std::invalid_argument);
    EXPECT_THROW(NoseHoover(300.0, 0.0, 1.0), std::invalid_argument);
    EXPECT_THROW(NoseHoover(300.0, 10.0, -1.0), std::invalid_argument);
}

TEST(NoseHoover, SetTimestepRejectsNonPositiveOrNan) {
    using ATV::cuda::md::NoseHoover;
    NoseHoover ok(300.0, 10.0, 1.0);
    EXPECT_THROW(ok.set_timestep(0.0), std::invalid_argument);
    EXPECT_THROW(ok.set_timestep(std::nan("")), std::invalid_argument);
}

// One atom has no thermal DOF after COM removal (Q = 0): the CPU twin leaves
// the velocities alone, and so must this one, instead of writing NaN.
TEST(NoseHoover, LaunchLeavesZeroDofSystemUntouched) {
    cpu::Frame host(1);
    host.span(kAtom_mass)[0] = 1;
    host.span(kAtom_vx)[0] = 0.01;
    StreamDeviceInput input(host);
    ASSERT_EQ(input.context.md.n_dof_global, 0);
    ATV::cuda::md::NoseHoover thermostat(300, 10, 1);
    thermostat.build({input.context, input.frame});
    thermostat.launch({input.context, input.frame, 0, 0});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, host);
    thermostat.destroy({input.context, input.frame});
    EXPECT_EQ(host.span(kAtom_vx)[0], ATV::cuda::mixed_t(0.01));
}

TEST(NoseHoover, LaunchMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("NoseHoover");
}
