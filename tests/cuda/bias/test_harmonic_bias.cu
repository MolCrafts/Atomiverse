#include <cmath>
#include <gtest/gtest.h>

#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/bias/harmonic_bias.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/force_codec.h"
#include "atomiverse/cuda/frame/transfer.cuh"

using namespace ATV;

namespace {
class HarmonicBias : public ::testing::Test {
  protected:
    cpu::Frame host{5};
    ATV::cuda::Frame device;
    ATV::cuda::Context runtime;
    ATV::cuda::bias::HarmonicBias bias{
        std::make_unique<cpu::bias::DihedralCV>(4, 7, 9, 11), 2.5, -0.5};

    void SetUp() override {
        host.box = cpu::Box::cubic(8);
        ATV::cuda::geom_t cell[] = {8, 0, 0, 0, 8, 0, 0, 0, 8};
        runtime.host_box.assign_cell(cell);
        const TagInt tags[] = {4, 7, 9, 11, 18};
        for (int i = 0; i < 5; ++i) {
            host.span(kAtom_tag)[i] = tags[i];
            host.span(kAtom_mass)[i] = 1;
            host.span(kAtom_x)[i] = i >= 2;
            host.span(kAtom_y)[i] = i == 0 || i == 4;
            host.span(kAtom_z)[i] = i == 3 ? 7 : 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                host.span(key)[i] = 0;
        }
        host.meta.get(kEnergy) = 1;
        host.meta.get(kStress) = {1, 2, 3, 4, 5, 6};
        device = cpu::to_cuda(host);
    }
    void TearDown() override {
        bias.destroy({runtime, device});
        ATV::cuda::destroy(device);
    }
};
} // namespace

TEST_F(HarmonicBias, LaunchMatchesCpuForStridedReorderedSubset) {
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
    host.meta.get(kStress) = {1, 2, 3, 4, 5, 6};
    std::swap(host.span(kAtom_tag)[0], host.span(kAtom_tag)[n]);
    auto device = cpu::to_cuda(host);
    std::swap(host.span(kAtom_tag)[0], host.span(kAtom_tag)[n]);
    cpu::Context cpu_ctx;
    ATV::cuda::Context gpu_ctx;
    cpu::bias::HarmonicBias cpu_bias(std::make_unique<cpu::bias::RmsdCV>(ref),
                                     3, 0.5);
    ATV::cuda::bias::HarmonicBias gpu_bias(
        std::make_unique<cpu::bias::RmsdCV>(ref), 3, 0.5);
    cpu_bias.build({cpu_ctx, host});
    cpu_bias.launch({cpu_ctx, host, 0, 0});
    gpu_bias.build({gpu_ctx, device});
    std::vector<std::int64_t> reordered(n + 1);
    for (int i = 0; i <= n; ++i)
        reordered[i] = host.span(kAtom_tag)[i];
    ATV_CUDA_CHECK(cudaMemcpy(device.atoms.tag, reordered.data(),
                              reordered.size() * sizeof(std::int64_t),
                              cudaMemcpyHostToDevice));
    gpu_bias.initialize_forces({gpu_ctx, device, 0, 0});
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
    for (int j = 0; j < 6; ++j) {
        const double expected = host.meta.get(kStress)[j];
        EXPECT_NEAR(result.meta.get(kStress)[j], expected,
                    1e-9 * std::abs(expected))
            << j;
    }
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

TEST_F(HarmonicBias, LaunchLeavesForcesUntouchedForEnergyOnly) {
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
    launch.stress_requested = false;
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

TEST_F(HarmonicBias, LaunchRemapsTagsAndMatchesCpuWithIndependentRequests) {
    bias.build({runtime, device});
    const std::int64_t tags[] = {18, 7, 9, 11, 4};
    ATV_CUDA_CHECK(cudaMemcpy(device.atoms.tag, tags, sizeof(tags),
                              cudaMemcpyHostToDevice));
    host.span(kAtom_tag)[0] = 18;
    host.span(kAtom_tag)[4] = 4;
    cpu::Context context;
    cpu::bias::HarmonicBias ref(
        std::make_unique<cpu::bias::DihedralCV>(4, 7, 9, 11), 2.5, -0.5);
    ref.build({context, host});
    cpu::Frame result(5);
    for (int mask : {4, 1, 2, 7}) {
        ATV::cuda::LaunchContext gpu{runtime, device, 0, 0};
        cpu::LaunchContext cpu_step{context, host, 0, 0};
        gpu.forces_requested = cpu_step.forces_requested = mask & 1;
        gpu.energy_requested = mask & 2;
        gpu.stress_requested = cpu_step.stress_requested = mask & 4;
        const double before = host.meta.get(kEnergy);
        ref.launch(cpu_step);
        if (!gpu.energy_requested)
            host.meta.get(kEnergy) = before;
        bias.launch(gpu);
        ATV::cuda::to_cpu(device, result);
        bias.on_retrieve({runtime, device});
        EXPECT_NEAR(bias.last_cv(), ref.last_cv(), 1e-12);
        EXPECT_NEAR(bias.last_bias_energy(), ref.last_bias_energy(), 1e-12);
        EXPECT_NEAR(result.meta.get(kEnergy), host.meta.get(kEnergy), 1e-9);
        for (int i = 0; i < 6; ++i)
            EXPECT_NEAR(result.meta.get(kStress)[i], host.meta.get(kStress)[i],
                        1e-9);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            for (int i = 0; i < 5; ++i)
                EXPECT_NEAR(result.span(key)[i], host.span(key)[i], 1e-9);
    }
}

TEST_F(HarmonicBias, BuildRejectsAmbiguousSelection) {
    const std::int64_t duplicate = 4;
    ATV_CUDA_CHECK(cudaMemcpy(device.atoms.tag + 4, &duplicate,
                              sizeof(duplicate), cudaMemcpyHostToDevice));
    EXPECT_THROW(bias.build({runtime, device}), std::runtime_error);
}

TEST_F(HarmonicBias, OnRetrieveReportsTransientMissingTag) {
    bias.build({runtime, device});
    const std::int64_t missing = 99, restored = 4;
    ATV_CUDA_CHECK(cudaMemcpy(device.atoms.tag, &missing, sizeof(missing),
                              cudaMemcpyHostToDevice));
    bias.launch({runtime, device, 0, 0});
    ATV_CUDA_CHECK(cudaMemcpy(device.atoms.tag, &restored, sizeof(restored),
                              cudaMemcpyHostToDevice));
    bias.launch({runtime, device, 0, 1});
    EXPECT_THROW(bias.on_retrieve({runtime, device}), std::runtime_error);
    ATV::cuda::to_cpu(device, host);
    EXPECT_EQ(host.meta.get(kEnergy), 1);
}

TEST_F(HarmonicBias, InvalidateInputsRecoversAfterCollinearDihedral) {
    bias.build({runtime, device});
    ATV_CUDA_CHECK(cudaMemset(device.atoms.y, 0, sizeof(*device.atoms.y)));
    bias.launch({runtime, device, 0, 0});
    EXPECT_THROW(bias.on_retrieve({runtime, device}), std::runtime_error);

    ATV_CUDA_CHECK(cudaMemcpy(device.atoms.y, device.atoms.y + 4,
                              sizeof(*device.atoms.y),
                              cudaMemcpyDeviceToDevice));
    bias.invalidate_inputs(InputChange::Geometry, {runtime, device});
    bias.launch({runtime, device, 0, 0});
    bias.on_retrieve({runtime, device});
    EXPECT_NEAR(bias.last_cv(), -0.5 * std::acos(-1.0), 1e-12);
}

TEST_F(HarmonicBias, InvalidateInputsDetectsDuplicateOutsideCachedRmsdRows) {
    cpu::Frame ref(2);
    for (int i = 0; i < 2; ++i) {
        ref.span(kAtom_tag)[i] = host.span(kAtom_tag)[i];
        // A collinear stretch gives an exactly representable unit yy moment.
        ref.span(kAtom_y)[i] = 3 * (1 - i);
        ref.span(kAtom_x)[i] = ref.span(kAtom_z)[i] = 0;
    }
    ATV::cuda::bias::HarmonicBias rmsd(std::make_unique<cpu::bias::RmsdCV>(ref),
                                       2, 0);
    rmsd.build({runtime, device});
    ATV::cuda::LaunchContext step{runtime, device, 0, 0};
    step.forces_requested = step.energy_requested = false;
    step.stress_requested = true;
    rmsd.launch(step);
    ATV::cuda::to_cpu(device, host);
    const auto before = host.meta.get(kStress);
    EXPECT_EQ(before[1], 3);
    const std::int64_t duplicate = 4;
    ATV_CUDA_CHECK(cudaMemcpy(device.atoms.tag + 4, &duplicate,
                              sizeof(duplicate), cudaMemcpyHostToDevice));
    rmsd.invalidate_inputs(InputChange::Identity, {runtime, device});
    rmsd.launch(step);
    rmsd.launch(step);
    EXPECT_THROW(rmsd.on_retrieve({runtime, device}), std::runtime_error);
    ATV::cuda::to_cpu(device, host);
    EXPECT_EQ(host.meta.get(kEnergy), 1);
    for (int j = 0; j < 6; ++j)
        EXPECT_EQ(host.meta.get(kStress)[j], before[j]);
    EXPECT_EQ(host.span(kAtom_fy)[0], 0);
    rmsd.destroy({runtime, device});
}
