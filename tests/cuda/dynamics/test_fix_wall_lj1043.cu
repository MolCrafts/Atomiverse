#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_wall_lj1043.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/dynamics/fix_wall_lj1043.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"

using namespace ATV;
namespace {
class FixWallLJ1043 : public ::testing::Test {
  protected:
    static constexpr int n = 517;
    cpu::Frame host{n};
    ATV::cuda::Frame device;
    ATV::cuda::Context runtime;
    ATV::cuda::md::FixWallLJ1043 wall{1, 1, 20, 0.010338, 3.4, 12};

    void SetUp() override {
        host.box = cpu::Box::cubic(32);
        for (int i = 0; i < n; ++i) {
            host.span(kAtom_tag)[i] = i + 1;
            host.span(kAtom_mass)[i] = 1;
            host.span(kAtom_y)[i] = 17 - i % 11;
            host.span(kAtom_fy)[i] = 0;
        }
        host.meta.get(kEnergy) = 0;
        device = cpu::to_cuda(host);
        wall.build({runtime, device});
    }
    void TearDown() override {
        wall.destroy({runtime, device});
        ATV::cuda::destroy(device);
    }
};
} // namespace

TEST_F(FixWallLJ1043, LaunchMatchesCpuAcrossCutoffAndPartialBlocks) {
    cpu::Context context;
    cpu::md::FixWallLJ1043 reference(1, 1, 20, 0.010338, 3.4, 12);
    reference.launch({context, host, 0, 0});
    wall.launch({runtime, device, 0, 0});
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    wall.on_retrieve({runtime, device});
    cpu::Frame result(n);
    ATV::cuda::to_cpu(device, result);
    EXPECT_NEAR(result.meta.get(kEnergy), host.meta.get(kEnergy), 1e-11);
    EXPECT_NEAR(wall.last_energy(), reference.last_energy(), 1e-11);
    for (int i = 0; i < n; ++i)
        EXPECT_NEAR(result.span(kAtom_fy)[i], host.span(kAtom_fy)[i],
                    1e-9 * std::abs(host.span(kAtom_fy)[i]))
            << i;
}

TEST_F(FixWallLJ1043, OnRetrieveLatchesFirstContactUntilReported) {
    using ATV::cuda::pos_t;
    const pos_t bad[] = {21, 20};
    const pos_t good[] = {16, 16};
    auto y = device.atoms.y;
    ATV_CUDA_CHECK(
        cudaMemcpy(y + 300, bad, sizeof(bad), cudaMemcpyHostToDevice));
    wall.launch({runtime, device, 0, 0});
    ATV_CUDA_CHECK(
        cudaMemcpy(y + 300, good, sizeof(good), cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpy(y, bad, sizeof(bad), cudaMemcpyHostToDevice));
    wall.launch({runtime, device, 0, 1});
    ATV_CUDA_CHECK(cudaMemcpy(y, good, sizeof(good), cudaMemcpyHostToDevice));
    wall.launch({runtime, device, 0, 2});
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    try {
        wall.on_retrieve({runtime, device});
        FAIL() << "missing contact";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find(
                      "atom 300 is on or behind the wall (axis y, side hi, "
                      "wall_pos=20.000000, coord=21.000000)"),
                  std::string::npos);
    }
    ATV::cuda::to_cpu(device, host);
    EXPECT_EQ(host.meta.get(kEnergy), 0);
    for (int i = 0; i < n; ++i)
        EXPECT_EQ(host.span(kAtom_fy)[i], 0);
    wall.launch({runtime, device, 0, 3});
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_NO_THROW(wall.on_retrieve({runtime, device}));
    EXPECT_LT(wall.last_energy(), 0);
}

TEST_F(FixWallLJ1043, GraphEpochRejectsEditedSideWithSameSign) {
    wall.side = 2;
    EXPECT_THROW(wall.graph_epoch(), std::invalid_argument);
}

TEST_F(FixWallLJ1043, LaunchRejectsEditedParametersWithoutGraphCapture) {
    wall.axis = -1;
    EXPECT_THROW(wall.launch({runtime, device, 0, 0}), std::invalid_argument);
    wall.axis = 1;
    wall.side = 2;
    EXPECT_THROW(wall.launch({runtime, device, 0, 0}), std::invalid_argument);
}

TEST_F(FixWallLJ1043, LaunchHonorsOutputRequests) {
    ATV::cuda::LaunchContext ctx{runtime, device, 0, 0};
    ctx.forces_requested = false;
    wall.launch(ctx);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    ATV::cuda::to_cpu(device, host);
    const auto energy = host.meta.get(kEnergy);
    EXPECT_LT(energy, 0);
    EXPECT_EQ(host.span(kAtom_fy)[0], 0);
    ctx.forces_requested = true;
    ctx.energy_requested = false;
    wall.launch(ctx);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    ATV::cuda::to_cpu(device, host);
    EXPECT_EQ(host.meta.get(kEnergy), energy);
    EXPECT_LT(host.span(kAtom_fy)[0], 0);
}
