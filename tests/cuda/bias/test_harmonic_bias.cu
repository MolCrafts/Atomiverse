#include <cmath>
#include <gtest/gtest.h>

#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/bias/harmonic_bias.cuh"
#include "atomiverse/cuda/device/error.cuh"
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
