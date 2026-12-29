#include <gtest/gtest.h>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_addforce.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/dynamics/fix_addforce.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"

using namespace ATV;

TEST(FixAddForce, BuildRejectsTiltedBoxAndMissingTypes)
{
    ATV::cuda::Context ctx;
    ATV::cuda::Frame device;
    device.n_local_ = 1;
    ATV::cuda::md::FixAddForce pull(.5, -.25, .125, 1);
    ATV::cuda::geom_t cell[] = {16, 0, 0, 0, 18, 0, 0, 0, 20};
    ctx.host_box.assign_cell(cell);
    EXPECT_THROW(pull.build({ctx, device}), std::invalid_argument);
    device.n_local_ = 0;
    cell[3] = 2;
    ctx.host_box.assign_cell(cell);
    EXPECT_THROW(pull.build({ctx, device}), std::runtime_error);
}

TEST(FixAddForce, InvalidateInputsRechecksChangedCell)
{
    ATV::cuda::Context ctx;
    ATV::cuda::Frame device;
    ATV::cuda::md::FixAddForce pull(.5, -.25, .125, 1);
    ATV::cuda::geom_t cell[] = {16, 0, 0, 0, 18, 0, 0, 0, 20};
    ctx.host_box.assign_cell(cell);
    pull.build({ctx, device});

    cell[0] = 24;
    ctx.host_box.assign_cell(cell);
    EXPECT_NO_THROW(pull.invalidate_inputs(InputChange::Cell, {ctx, device}));
    cell[3] = 2;
    ctx.host_box.assign_cell(cell);
    EXPECT_THROW(pull.invalidate_inputs(InputChange::Geometry | InputChange::Cell, {ctx, device}), std::runtime_error);
}

TEST(FixAddForce, LaunchMatchesCpuAcrossBlocksAndRequestMasks)
{
    constexpr int n = ATV::cuda::kDefaultBlock + 1;
    cpu::Frame host(n);
    host.box = cpu::Box::orthorhombic(16, 18, 20);
    for (int i = 0; i < n; ++i)
    {
        host.span(kAtom_tag)[i] = i + 1;
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_type)[i] = 1 + i % 2;
        host.span(kAtom_x)[i] = 1.5 + (i % 13) * .25;
        host.span(kAtom_y)[i] = 2 + (i % 7) * .5;
        host.span(kAtom_z)[i] = 3 + (i % 11) * .125;
        host.span(kAtom_image)(i, 0) = i % 5 - 2;
        host.span(kAtom_image)(i, 1) = i % 3 - 1;
        host.span(kAtom_image)(i, 2) = i % 7 - 3;
        host.span(kAtom_fx)[i] = host.span(kAtom_fy)[i] = host.span(kAtom_fz)[i] = 0;
    }
    host.meta.get(kEnergy) = 7;
    host.meta.get(kStress) = {1, 2, 3, -4, -5, -6};
    cpu::Context cpu_ctx;
    ATV::cuda::Context ctx;
    ATV::cuda::geom_t cell[] = {16, 0, 0, 0, 18, 0, 0, 0, 20};
    ctx.host_box.assign_cell(cell);
    auto device = cpu::to_cuda(host);
    cpu::Frame result(n);
    for (auto [mask, type] : {std::pair{1, 1}, {2, 1}, {3, 1}, {0, 1}, {3, 99}})
    {
        cpu::md::FixAddForce ref(.5, -.25, .125, type);
        ATV::cuda::md::FixAddForce pull(.5, -.25, .125, type);
        pull.build({ctx, device});
        ATV::cuda::LaunchContext launch{ctx, device, 0, 0};
        launch.forces_requested = ((mask & 1) != 0);
        launch.energy_requested = ((mask & 2) != 0);
        pull.launch(launch);
        ATV::cuda::to_cpu(device, result);
        cpu::LaunchContext cpu_launch{cpu_ctx, host, 0, 0};
        cpu_launch.forces_requested = launch.forces_requested;
        const double before = host.meta.get(kEnergy);
        ref.launch(cpu_launch);
        if (!launch.energy_requested)
            host.meta.get(kEnergy) = before;
        EXPECT_EQ(result.meta.get(kEnergy), host.meta.get(kEnergy));
        EXPECT_EQ(result.meta.get(kStress), host.meta.get(kStress));
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            for (int i = 0; i < n; ++i)
                EXPECT_NEAR(result.span(key)[i], host.span(key)[i], 1e-12);
        }
    }
    ATV::cuda::destroy(device);
}

TEST(FixAddForce, GraphEpochTracksEveryLaunchParameter)
{
    ATV::cuda::md::FixAddForce pull(.5, -.25, .125, 1);
    const auto epoch = pull.graph_epoch();
    pull.set_force(-.5, .25, .125);
    const auto switched = pull.graph_epoch();
    EXPECT_NE(epoch, switched);
    EXPECT_EQ(switched, pull.graph_epoch());
    for (int k = 0; k < 3; ++k)
    {
        const auto before = pull.graph_epoch();
        pull.set_force(pull.Fx() + static_cast<double>(k == 0), pull.Fy() + static_cast<double>(k == 1),
                       pull.Fz() + static_cast<double>(k == 2));
        EXPECT_NE(before, pull.graph_epoch());
    }
}
