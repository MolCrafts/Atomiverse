/// @file tests/cuda/dynamics/test_fix_oscillating_efield.cu
/// @brief Single-launch checks for the device cosine field.
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_oscillating_efield.h"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/dynamics/fix_oscillating_efield.cuh"
#include "cuda/dynamics/noise_helpers.h"

using namespace ATV;
using ATV::cuda::md::FixOscillatingEfield;
using atv_test::dynamics::StreamDeviceInput;

TEST(FixOscillatingEfield, LaunchMatchesCpuAcrossPartialFinalBlock) {
    constexpr int n = ATV::cuda::kDefaultBlock + 3;
    cpu::Frame host(n);
    host.box = cpu::Box::cubic(10.);
    host.meta.get(kEnergy) = 0.;
    for (int i = 0; i < n; ++i) {
        host.span(kAtom_tag)[i] = i + 1;
        host.span(kAtom_mass)[i] = 1.;
        host.span(kAtom_charge)[i] = i % 2 ? -.5 : 1.;
        host.span(kAtom_x)[i] = i % 10;
        host.span(kAtom_y)[i] = 2.;
        host.span(kAtom_z)[i] = .25;
        host.span(kAtom_image)(i, 2) = i % 3 - 1;
    }
    StreamDeviceInput input(host);
    ATV::cuda::geom_t cell[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    input.context.host_box.assign_cell(cell);
    cpu::Context context;
    cpu::md::FixOscillatingEfield reference(2., -1., 3., 8., 1., .21);
    FixOscillatingEfield field(2., -1., 3., 8., 1., .21);
    const auto stage = slot_of(md::Phase::post_force);
    field.launch({input.context, input.frame, stage, 2});
    reference.launch({context, host, stage, 2});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    cpu::Frame result(n);
    ATV::cuda::to_cpu(input.frame, result);
    EXPECT_NEAR(result.meta.get(kEnergy), host.meta.get(kEnergy),
                1e-9 * std::abs(host.meta.get(kEnergy)));
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(result.span(key)[i], host.span(key)[i],
                        1e-9 * std::abs(host.span(key)[i]))
                << i;
}

TEST(FixOscillatingEfield, LaunchSelectsSetupOrDeviceStepAndHonoursRequests) {
    cpu::Frame host(1);
    host.box = cpu::Box::cubic(10.);
    host.span(kAtom_charge)[0] = -.5;
    host.span(kAtom_tag)[0] = 1;
    host.span(kAtom_mass)[0] = 1;
    host.span(kAtom_x)[0] = 2;
    host.span(kAtom_image)(0, 0) = -1;
    host.span(kAtom_image)(0, 1) = 1;
    host.meta.get(kEnergy) = 0;
    StreamDeviceInput input(host);
    ATV::cuda::geom_t cell[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    input.context.host_box.assign_cell(cell);
    long long* step = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&step), sizeof(*step)));
    const long long one = 1;
    ATV_CUDA_CHECK(cudaMemcpy(step, &one, sizeof(one), cudaMemcpyHostToDevice));
    input.context.device_step = step;
    FixOscillatingEfield field(2., -1., 0., 4., 2., M_PI / 3);
    field.as_timestep_consumer()->set_timestep(1.);
    ATV::cuda::LaunchContext ctx{input.context, input.frame,
                                 slot_of(md::Phase::post_force), 0};
    ctx.initializing_forces = true;
    ctx.forces_requested = false;
    field.initialize_forces(ctx);
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, host);
    EXPECT_NEAR(host.meta.get(kEnergy), -6.5, 1e-11);
    EXPECT_EQ(host.span(kAtom_fx)[0], 0.);
    ctx.initializing_forces = false;
    ctx.forces_requested = true;
    ctx.energy_requested = false;
    field.launch(ctx);
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, host);
    ATV_CUDA_CHECK(cudaFree(step));
    EXPECT_NEAR(host.span(kAtom_fx)[0], .5, 1e-9);
    EXPECT_NEAR(host.span(kAtom_fy)[0], -.25, 1e-9);
    EXPECT_NEAR(host.meta.get(kEnergy), -6.5, 1e-11);
}

TEST(FixOscillatingEfield, LaunchSamplesConstantLimitInRealUnits) {
    cpu::Frame host(1);
    host.span(kAtom_charge)[0] = 1.;
    host.span(kAtom_tag)[0] = 1;
    host.span(kAtom_mass)[0] = 1;
    StreamDeviceInput input(host);
    input.context.units = units::from_style("real");
    FixOscillatingEfield field(.03, 0, 0, 1., 1.);
    field.build({input.context, input.frame});
    field.launch({input.context, input.frame, slot_of(md::Phase::force), 16});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, host);
    EXPECT_NEAR(host.span(kAtom_fx)[0], .6918164349185708, 1e-9);
}

TEST(FixOscillatingEfield, GraphEpochTracksAllScheduleParameters) {
    FixOscillatingEfield field(1, 2, 3, 4, 5, 6);
    const auto original = field.graph_epoch();
    EXPECT_EQ(field.graph_epoch(), original);
    field.Ex0 = -field.Ex0;
    field.Ey0 = -field.Ey0;
    EXPECT_NE(field.graph_epoch(), original);

    const auto edited = field.graph_epoch();
    field = FixOscillatingEfield(1, 2, 3, 4, 5, 6);
    EXPECT_GT(field.graph_epoch(), edited);
    for (auto* p : {&field.Ex0, &field.Ey0, &field.Ez0, &field.period,
                    &field.dt, &field.phase}) {
        const auto before = field.graph_epoch();
        *p += .125;
        EXPECT_NE(field.graph_epoch(), before);
    }
}

TEST(FixOscillatingEfield, GraphEpochRejectsInvalidEditsBeforeObservation) {
    FixOscillatingEfield field(1, 2, 3, 4, 5, 6);
    const auto original = field.graph_epoch();
    field.Ex0 = 7;
    field.period = 0;
    EXPECT_THROW(field.graph_epoch(), std::invalid_argument);
    field.Ex0 = 1;
    field.period = 4;
    EXPECT_EQ(field.graph_epoch(), original);
}

TEST(FixOscillatingEfield, LaunchRejectsInvalidSchedules) {
    ATV::cuda::Context ctx;
    ATV::cuda::Frame frame;
    FixOscillatingEfield field(1, 2, 3, 4, 5, 6);
    for (auto* p : {&field.Ex0, &field.Ey0, &field.Ez0, &field.period,
                    &field.dt, &field.phase}) {
        const auto saved = *p;
        *p = std::numeric_limits<double>::infinity();
        EXPECT_THROW(field.launch({ctx, frame, 0, 0}), std::invalid_argument);
        *p = saved;
    }
    EXPECT_THROW(field.set_timestep(0.), std::invalid_argument);
    field.period = -1.;
    EXPECT_THROW(field.launch({ctx, frame, 0, 0}), std::invalid_argument);
}
