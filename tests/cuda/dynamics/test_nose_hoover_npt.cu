/// @file tests/cuda/dynamics/test_nose_hoover_npt.cu
/// @brief Unit tests of `cuda::md::NoseHooverNPT`
///        (cuda/dynamics/nose_hoover_npt.cuh): construction, a launch
///        captured into a CUDA graph without host readback, and one MD step
///        (fixed and ramped targets) against the CPU class.
#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/dynamics/nose_hoover_npt.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include <cmath>
#include <gtest/gtest.h>

#include "cuda/dynamics/md_parity_helpers.h"

TEST(NoseHooverNPT, ConstructorStoresNameAndTargetTemperature) {
    ATV::cuda::md::NoseHooverNPT npt{300, 100, 0, 1000, 0.5};
    EXPECT_EQ(npt.name(), "nose_hoover_npt");
    EXPECT_DOUBLE_EQ(npt.T_target(), 300);
}

TEST(NoseHooverNPT, LaunchIsGraphCapturableWithoutHostReadback) {
    ATV::cpu::Frame host(2);
    host.box = ATV::cpu::Box::cubic(10);
    host.span(ATV::kAtom_mass)[0] = host.span(ATV::kAtom_mass)[1] = 1;
    auto device = ATV::cpu::to_cuda(host);
    cudaStream_t stream;
    ATV_CUDA_CHECK(cudaStreamCreate(&stream));
    ATV::cuda::Context context{};
    context.stream = stream;
    context.md.n_dof_global = ATV::md::degrees_of_freedom(2);
    ATV::cuda::md::NoseHooverNPT npt{300, 100, 0, 1000, 0.5};
    npt.build({context, device});
    npt.initialize_forces(
        {context, device, ATV::slot_of(ATV::md::Phase::end_of_step), 0, true});
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    npt.launch(
        {context, device, ATV::slot_of(ATV::md::Phase::initial_integrate), 0});
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t executable;
    ATV_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(executable, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    ATV::cuda::to_cpu(device, host);
    EXPECT_TRUE(std::isfinite(host.box.volume()));
    npt.destroy({context, device});
    ATV_CUDA_CHECK(cudaGraphExecDestroy(executable));
    ATV_CUDA_CHECK(cudaGraphDestroy(graph));
    ATV::cuda::destroy(device);
    ATV_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST(NoseHooverNPT, LaunchMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("NoseHooverNPT");
}

TEST(NoseHooverNPT, LaunchWithRampedTargetsMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("NoseHooverNPTRamp");
}

TEST(NoseHooverNPT, LaunchRemapsInitialBoxWithAtomCountUnderConstrainedDof) {
    using namespace ATV;
    constexpr int n = 2;
    constexpr double dt = 0.2, kT = 2.0;
    cpu::Frame host(n);
    host.box = cpu::Box::cubic(10.0);
    for (int i = 0; i < n; ++i) {
        host.span(kAtom_mass)[i] = 1.0;
        host.span(kAtom_y)[i] = 2.0 + i;
        host.span(kAtom_vy)[i] = i ? -1.0 : 1.0;
    }
    host.meta.get(kKinetic) = 1.0;
    auto device = cpu::to_cuda(host);
    ATV::cuda::Context context{};
    context.md.n_dof_global = md::degrees_of_freedom(n, 2);
    ATV::cuda::md::NoseHooverNPT npt{kT, 1, 0, 1, dt, 0, 1, 0};
    npt.build({context, device});
    npt.initialize_forces(
        {context, device, slot_of(md::Phase::end_of_step), 0, true});
    npt.launch({context, device, slot_of(md::Phase::initial_integrate), 0});
    ATV::cuda::to_cpu(device, host);
    // FixNH::nh_omega_dot at the initial temperature: V*P = 2*KE/3.
    const double mass = (n + 1) * kT;
    const double omega_dot = (2.0 / 3.0 + 2.0 / (3.0 * n)) / mass * dt / 2.0;
    const double half = std::exp(0.5 * dt * omega_dot);
    const double tol =
        sizeof(ATV::cuda::mixed_t) == sizeof(float) ? 2e-6 : 1e-13;
    EXPECT_NEAR(host.box.length(1), 10.0 * half * half, 10.0 * tol);
    EXPECT_NEAR(host.span(kAtom_y)[0],
                (2.0 * half + host.span(kAtom_vy)[0] * dt) * half, tol);
    npt.destroy({context, device});
    ATV::cuda::destroy(device);
}
