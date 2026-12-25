#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/dynamics/fix_move.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/dynamics/fix_move.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"

using namespace ATV;

TEST(FixMove, BuildRejectsDuplicateOrAbsentSelection) {
    cpu::Frame host(2);
    host.box = cpu::Box::cubic(10);
    host.span(kAtom_tag)[0] = 17;
    host.span(kAtom_tag)[1] = 18;
    host.span(kAtom_type)[0] = host.span(kAtom_type)[1] = 1;
    auto device = cpu::to_cuda(host);
    ATV::cuda::Context ctx;
    ATV::cuda::md::FixMove duplicate(0, 0, 1, 1, .5), absent(0, 0, 1, 2, .5);
    ATV_CUDA_CHECK(cudaMemcpy(device.atoms.tag + 1, device.atoms.tag,
                              sizeof(std::int64_t), cudaMemcpyDeviceToDevice));
    EXPECT_THROW(duplicate.build({ctx, device}), std::invalid_argument);
    EXPECT_THROW(absent.build({ctx, device}), std::runtime_error);
    ATV::cuda::destroy(device);
}

TEST(FixMove, InitializeForcesProjectsOnlyRequestedSelection) {
    cpu::Frame host(2);
    host.box = cpu::Box::cubic(10);
    host.span(kAtom_tag)[0] = 17;
    host.span(kAtom_tag)[1] = 21;
    host.span(kAtom_type)[0] = 1;
    host.span(kAtom_type)[1] = 2;
    host.span(kAtom_vx)[0] = 7;
    host.span(kAtom_x)[0] = 3;
    auto device = cpu::to_cuda(host);
    ATV::cuda::Context ctx;
    ATV::cuda::md::FixMove move(1, 2, 3, 1, .5);
    move.build({ctx, device});
    using Word = ATV::cuda::fixed_t;
    for (auto p : {device.atoms.fx, device.atoms.fy, device.atoms.fz})
        ATV_CUDA_CHECK(cudaMemset(p, 1, 2 * sizeof(Word)));
    ATV::cuda::LaunchContext post{ctx, device, slot_of(md::Phase::post_force),
                                  12};
    for (bool requested : {false, true}) {
        post.forces_requested = requested;
        move.initialize_forces(post);
        for (auto p : {device.atoms.fx, device.atoms.fy, device.atoms.fz}) {
            Word words[2];
            ATV_CUDA_CHECK(
                cudaMemcpy(words, p, sizeof(words), cudaMemcpyDeviceToHost));
            EXPECT_NE(words[1], Word{});
            EXPECT_EQ(words[0], requested ? Word{} : words[1]);
        }
    }
    ATV::cuda::to_cpu(device, host, false);
    EXPECT_EQ(host.span(kAtom_x)[0], 3);
    EXPECT_EQ(host.span(kAtom_vx)[0], 7);
    move.destroy({ctx, device});
    ATV::cuda::destroy(device);
}

TEST(FixMove, LaunchReplaysDeviceStepAcrossPermutationAndBothFaces) {
    cpu::Frame host(3);
    host.box = cpu::Box::cubic(10);
    for (int i = 0; i < 3; ++i) {
        host.span(kAtom_tag)[i] = 1000000 - 123 * i;
        host.span(kAtom_type)[i] = i == 2 ? 2 : 1;
    }
    host.span(kAtom_x)[0] = 9.75;
    host.span(kAtom_y)[0] = .25;
    host.span(kAtom_image)(0, 2) = -1;
    host.span(kAtom_x)[1] = 4;
    host.span(kAtom_x)[2] = 6;
    auto device = cpu::to_cuda(host);
    ATV::cuda::Context ctx;
    ATV::cuda::geom_t cell[] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    ctx.host_box.assign_cell(cell);
    ATV::cuda::md::FixMove move(1, -1, 0, 1, .125);
    auto* consumer = move.as_timestep_consumer();
    EXPECT_THROW(consumer->set_timestep(0), std::invalid_argument);
    const auto epoch = move.graph_epoch();
    consumer->set_timestep(.5);
    EXPECT_NE(move.graph_epoch(), epoch);
    const auto updated = move.graph_epoch();
    consumer->set_timestep(.5);
    EXPECT_EQ(move.graph_epoch(), updated);
    move.build({ctx, device});
    const auto post = slot_of(md::Phase::post_force);
    move.initialize_forces({ctx, device, post, 12});
    move.initialize_forces({ctx, device, post, 13});
    auto reference = host;
    cpu::Context cpu_ctx;
    cpu::md::FixMove cpu_move(1, -1, 0, 1, .5);
    cpu_move.build({cpu_ctx, reference});
    cpu_move.initialize_forces({cpu_ctx, reference, post, 12});
    reference.copy_row_from(host, 0, 1);
    reference.copy_row_from(host, 1, 0);
    std::int64_t tags[] = {host.span(kAtom_tag)[1], host.span(kAtom_tag)[0]};
    ATV_CUDA_CHECK(cudaMemcpy(device.atoms.tag, tags, sizeof(tags),
                              cudaMemcpyHostToDevice));
    cudaStream_t stream;
    ATV_CUDA_CHECK(cudaStreamCreate(&stream));
    ctx.stream = stream;
    thrust::device_vector<long long> step(1);
    ctx.device_step = step.data().get();
    cudaGraph_t graph;
    ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    move.launch({ctx, device, slot_of(md::Phase::initial_integrate), 99});
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec;
    ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    for (int s = 12; s <= 13; ++s) {
        step[0] = s;
        ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        ATV::cuda::to_cpu(device, host);
        cpu_move.launch(
            {cpu_ctx, reference, slot_of(md::Phase::initial_integrate), s});
        for (int i = 0; i < 3; ++i) {
            double x = reference.span(kAtom_x)[i];
            double y = reference.span(kAtom_y)[i];
            double z = reference.span(kAtom_z)[i];
            auto images = reference.span(kAtom_image);
            reference.box.wrap_into(x, y, z, images.data() + 3 * i);
            EXPECT_EQ(host.span(kAtom_x)[i], x);
            EXPECT_EQ(host.span(kAtom_y)[i], y);
            EXPECT_EQ(host.span(kAtom_z)[i], z);
            for (int axis = 0; axis < 3; ++axis)
                EXPECT_EQ(host.span(kAtom_image)(i, axis), images(i, axis));
            for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
                EXPECT_EQ(host.span(key)[i], reference.span(key)[i]);
        }
        EXPECT_EQ(host.span(kAtom_x)[0], 4.5 + .5 * (s - 12));
        EXPECT_EQ(host.span(kAtom_x)[1], .25 + .5 * (s - 12));
        EXPECT_EQ(host.span(kAtom_y)[1], 9.75 - .5 * (s - 12));
        EXPECT_EQ(host.span(kAtom_image)(1, 0), 1);
        EXPECT_EQ(host.span(kAtom_image)(1, 1), -1);
        EXPECT_EQ(host.span(kAtom_image)(1, 2), -1);
        EXPECT_EQ(host.span(kAtom_x)[2], 6);
    }
    cpu_move.destroy({cpu_ctx, reference});
    ATV_CUDA_CHECK(cudaGraphExecDestroy(exec));
    ATV_CUDA_CHECK(cudaGraphDestroy(graph));
    move.destroy({ctx, device});
    ATV::cuda::destroy(device);
    ATV_CUDA_CHECK(cudaStreamDestroy(stream));
}
