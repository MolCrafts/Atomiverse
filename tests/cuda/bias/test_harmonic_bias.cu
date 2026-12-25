#include <gtest/gtest.h>

#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/bias/harmonic_bias.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/force_codec.h"
#include "atomiverse/cuda/frame/transfer.cuh"

using namespace ATV;

TEST(HarmonicBias, LaunchMatchesCpuForStridedReorderedSubset) {
    constexpr int n = 517;
    cpu::Frame ref(n), host(n + 1), result(n + 1);
    host.box = cpu::Box::cubic(50);
    for (int i = 0; i <= n; ++i) {
        const int row = n - i;
        host.span(kAtom_tag)[row] = i + 1;
        host.span(kAtom_mass)[row] = 1;
        host.span(kAtom_type)[row] = 0;
        host.span(kAtom_fx)[row] = host.span(kAtom_fy)[row] =
            host.span(kAtom_fz)[row] = 0;
        const double x = i % 7, y = i % 11, z = i % 13;
        host.span(kAtom_x)[row] = 15 - y;
        host.span(kAtom_y)[row] = 2 + x + 0.125 * (i % 3);
        host.span(kAtom_z)[row] = z + 0.25 * (i % 5);
        if (i < n) {
            ref.span(kAtom_tag)[i] = i + 1;
            ref.span(kAtom_x)[i] = x;
            ref.span(kAtom_y)[i] = y;
            ref.span(kAtom_z)[i] = z;
        }
    }
    host.meta.get(kEnergy) = 1;
    auto device = cpu::to_cuda(host);
    cpu::Context cpu_ctx;
    ATV::cuda::Context gpu_ctx;
    cpu::bias::HarmonicBias cpu_bias(std::make_unique<cpu::bias::RmsdCV>(ref),
                                     3, 0.5);
    ATV::cuda::bias::HarmonicBias gpu_bias(
        std::make_unique<cpu::bias::RmsdCV>(ref), 3, 0.5);
    cpu_bias.build({cpu_ctx, host});
    cpu_bias.launch({cpu_ctx, host, 0, 0});
    gpu_bias.build({gpu_ctx, device});
    gpu_bias.launch({gpu_ctx, device, 0, 0});
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    gpu_bias.on_retrieve({gpu_ctx, device});
    ATV::cuda::to_cpu(device, result);
    gpu_bias.destroy({gpu_ctx, device});
    ATV::cuda::destroy(device);
    EXPECT_NEAR(gpu_bias.last_cv(), cpu_bias.last_cv(),
                1e-9 * cpu_bias.last_cv());
    EXPECT_NEAR(gpu_bias.last_bias_energy(), cpu_bias.last_bias_energy(),
                1e-9 * cpu_bias.last_bias_energy());
    EXPECT_NEAR(result.meta.get(kEnergy), host.meta.get(kEnergy),
                1e-9 * host.meta.get(kEnergy));
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (int i = 0; i <= n; ++i) {
            const double expected = host.span(key)[i];
            const double tolerance =
                sizeof(ATV::cuda::force_t) == sizeof(double)
                    ? 1e-9 * std::abs(expected)
                    : ATV::cuda::kForceFixedResolution;
            EXPECT_NEAR(result.span(key)[i], expected, tolerance) << i;
        }
}

TEST(HarmonicBias, LaunchLeavesForcesUntouchedForEnergyOnly) {
    cpu::Frame ref(2), host(2);
    host.box = cpu::Box::cubic(20);
    for (int i = 0; i < 2; ++i) {
        ref.span(kAtom_tag)[i] = host.span(kAtom_tag)[i] = i + 1;
        host.span(kAtom_mass)[i] = 1;
        ref.span(kAtom_x)[i] = i;
        host.span(kAtom_x)[i] = 3 * i;
        ref.span(kAtom_y)[i] = ref.span(kAtom_z)[i] = 0;
        host.span(kAtom_y)[i] = host.span(kAtom_z)[i] = 0;
    }
    host.meta.get(kEnergy) = 0;
    auto device = cpu::to_cuda(host);
    ATV::cuda::Context ctx;
    ATV::cuda::bias::HarmonicBias bias(std::make_unique<cpu::bias::RmsdCV>(ref),
                                       2, 0);
    bias.build({ctx, device});
    ATV::cuda::LaunchContext launch{ctx, device, 0, 0};
    launch.forces_requested = false;
    bias.launch(launch);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    bias.on_retrieve({ctx, device});
    ATV::cuda::to_cpu(device, host);
    bias.destroy({ctx, device});
    ATV::cuda::destroy(device);
    EXPECT_EQ(bias.last_cv(), 1);
    EXPECT_EQ(host.meta.get(kEnergy), 1);
    EXPECT_EQ(host.span(kAtom_fx)[0], 0);
    EXPECT_EQ(host.span(kAtom_fx)[1], 0);
}
