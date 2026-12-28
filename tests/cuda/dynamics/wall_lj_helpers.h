#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include <gtest/gtest.h>

namespace atv_test
{
using namespace ATV;

template <class HostWall, class DeviceWall>
void compare_wall(int side)
{
    constexpr int n = 517;
    cpu::Context cpu_ctx;
    ATV::cuda::Context gpu_ctx;
    for (bool forces : {false, true})
    {
        for (bool stress : {false, true})
        {
            cpu::Frame f(n);
            f.box = cpu::Box::cubic(32);
            for (int i = 0; i < n; ++i)
            {
                f.span(kAtom_tag)[i] = i + 1;
                f.span(kAtom_mass)[i] = 1;
                f.span(kAtom_y)[i] = 12 - side * (1.5 + 0.5 * (i % 8));
                f.span(kAtom_fy)[i] = 0;
            }
            f.meta.get(kEnergy) = 0;
            f.meta.get(kStress) = {};
            auto device = cpu::to_cuda(f);
            HostWall ref(1, side, 12, 0.5, 2, 4);
            DeviceWall wall(1, side, 12, 0.5, 2, 4);
            wall.build({gpu_ctx, device});
            ref.launch({cpu_ctx, f, 0, 0, forces, stress});
            ATV::cuda::LaunchContext ctx{gpu_ctx, device, 0, 0};
            ctx.forces_requested = forces;
            ctx.stress_requested = stress;
            ctx.energy_requested = forces;
            wall.launch(ctx);
            wall.on_retrieve({gpu_ctx, device});
            cpu::Frame result(n);
            ATV::cuda::to_cpu(device, result);
            const auto compare = [](double got, double expected) {
                EXPECT_NEAR(got, expected, 1e-9 * std::abs(expected));
            };
            compare(result.meta.get(kEnergy), ctx.energy_requested ? f.meta.get(kEnergy) : 0);
            compare(wall.last_reaction(), ref.last_reaction());
            for (int k = 0; k < 6; ++k)
                compare(result.meta.get(kStress)[k], f.meta.get(kStress)[k]);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                for (int i = 0; i < n; ++i)
                    compare(result.span(key)[i], f.span(key)[i]);
            }
            wall.destroy({gpu_ctx, device});
            ATV::cuda::destroy(device);
        }
    }
}

template <class Wall>
void wall_contact()
{
    constexpr int n = 301;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(32);
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_z)[i] = 3;
        f.span(kAtom_fz)[i] = 0;
    }
    f.meta.get(kEnergy) = 0;
    f.meta.get(kStress) = {};
    auto device = cpu::to_cuda(f);
    ATV::cuda::Context ctx;
    Wall wall(2, -1, 1, 0.5, 2, 4);
    wall.build({ctx, device});
    const ATV::cuda::pos_t bad[] = {0, 1};
    const ATV::cuda::pos_t good[] = {3, 3};
    for (int row : {299, 0})
    {
        auto* z = device.atoms.z + row;
        ATV_CUDA_CHECK(cudaMemcpy(z, bad, sizeof(bad), cudaMemcpyHostToDevice));
        wall.launch({ctx, device, 0, 0});
        ATV_CUDA_CHECK(cudaMemcpy(z, good, sizeof(good), cudaMemcpyHostToDevice));
    }
    try
    {
        wall.on_retrieve({ctx, device});
        FAIL() << "missing contact";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("atom 299 on axis z, plane 1.000000, coordinate 0.000000"),
                  std::string::npos);
    }
    ATV::cuda::to_cpu(device, f);
    EXPECT_EQ(f.meta.get(kEnergy), 0);
    EXPECT_EQ(f.meta.get(kStress)[2], 0);
    for (int i = 0; i < n; ++i)
        EXPECT_EQ(f.span(kAtom_fz)[i], 0);
    wall.launch({ctx, device, 0, 1});
    EXPECT_NO_THROW(wall.on_retrieve({ctx, device}));
    EXPECT_NE(wall.last_reaction(), 0);
    wall.destroy({ctx, device});
    ATV::cuda::destroy(device);
}
} // namespace atv_test
