#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "atomiverse/cuda/dynamics/const_pot_bo.cuh"
#include "cpu/dynamics/electrode_registration_helpers.h"
#include "cuda/dynamics/noise_helpers.h"
#include <limits>

namespace {
using namespace ATV;
using ATV::cuda::md::ConstPotBO;
using atv_test::dynamics::StreamDeviceInput;
TEST(ConstPotBO, LaunchMatchesCpuConstrainedMinimum) {
    cpu::Frame f(4);
    f.box = cpu::Box::cubic(32);
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_tag)[i] = 10 - i;
        f.span(kAtom_type)[i] = 1 + i / 2 + (i == 3);
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_charge)[i] = i == 3 ? .25 : 0;
        f.span(kAtom_x)[i] = i + 2;
        f.span(kAtom_y)[i] = 1;
        f.span(kAtom_z)[i] = i * 2;
    }
    f.rebuild_tag_index(0, 4);
    StreamDeviceInput input(f);
    cpu::Context ctx;
    cpu::md::ConstPotBO ref(1.4);
    ConstPotBO device(1.4);
    auto setup = [](auto& bo) {
        bo.add_electrode(1, .5, .8).add_electrode_charge(2, -.125);
        bo.rebuild_matrix_every_step = true;
        bo.Ez = .05;
        bo.write_electrode_forces = true;
    };
    setup(ref);
    setup(device);
    ref.build({ctx, f});
    device.build({input.context, input.frame});
    ATV_CUDA_CHECK(
        cudaStreamBeginCapture(input.stream, cudaStreamCaptureModeThreadLocal));
    device.launch({input.context, input.frame, 0, 0});
    cudaGraph_t graph;
    ATV_CUDA_CHECK(cudaStreamEndCapture(input.stream, &graph));
    size_t count = 0;
    ATV_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    ATV_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
    for (auto node : nodes) {
        cudaGraphNodeType type;
        ATV_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        EXPECT_NE(type, cudaGraphNodeTypeMemAlloc);
        EXPECT_NE(type, cudaGraphNodeTypeMemFree);
    }
    cudaGraphExec_t exec;
    ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    for (int step = 0; step < 3; ++step) {
        const cuda::pos_t x = 2 + 0.25 * step;
        f.span(kAtom_x)[0] = x;
        // Exchange the two same-type sites between graph replays. Their
        // different z coordinates distinguish the two charges in the field.
        auto tags = f.span(kAtom_tag);
        std::swap(tags[0], tags[1]);
        f.clear_tag_index();
        f.rebuild_tag_index(0, 4);
        const std::int64_t moved[] = {tags[0], tags[1]};
        ATV_CUDA_CHECK(cudaMemcpyAsync(input.frame.atoms.tag, moved,
                                       sizeof(moved), cudaMemcpyHostToDevice,
                                       input.stream));
        ref.launch({ctx, f, 0, step});
        ATV_CUDA_CHECK(cudaMemcpyAsync(input.frame.atoms.x, &x, sizeof(x),
                                       cudaMemcpyHostToDevice, input.stream));
        ATV_CUDA_CHECK(cudaGraphLaunch(exec, input.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
        device.on_retrieve({input.context, input.frame});
        ASSERT_EQ(device.n_electrode(), 3);
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(device.charges()[i], ref.charges()[i],
                        1e-9 * std::abs(ref.charges()[i]));
        cuda::force_t published[4];
        ATV_CUDA_CHECK(cudaMemcpy(published, input.frame.atoms.charge,
                                  sizeof(published), cudaMemcpyDeviceToHost));
        for (int row = 0; row < 3; ++row)
            EXPECT_EQ(published[row],
                      cuda::force_t(device.charges()[tags[row] - 8]));
        EXPECT_EQ(published[3], .25);
        EXPECT_NEAR(device.total_charge(1), -.125, 1e-12);
        EXPECT_NEAR(device.electrode_potential(1), ref.electrode_potential(1),
                    1e-9 * std::abs(ref.electrode_potential(1)));
        EXPECT_LT(device.solve_residual(), 1e-12);
    }
    ATV_CUDA_CHECK(cudaGraphExecDestroy(exec));
    ATV_CUDA_CHECK(cudaGraphDestroy(graph));
}
TEST(ConstPotBO, LaunchProjectsGlobalChargeAcrossIonTiles) {
    constexpr int n = 2051;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(32);
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_tag)[i] = n - i;
        f.span(kAtom_type)[i] = i < 2 ? 1 : 2;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_charge)[i] = i < 2 ? 7 : 1. / 4096;
        f.span(kAtom_x)[i] = i < 2 ? 2 * i : 1;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
    }
    StreamDeviceInput input(f);
    ConstPotBO bo(1);
    bo.add_electrode(1, .5);
    bo.global_electroneutrality = true;
    bo.build({input.context, input.frame});
    for (int step = 0; step < 2; ++step)
        bo.launch({input.context, input.frame, 0, step});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    bo.on_retrieve({input.context, input.frame});
    constexpr double target = -(n - 2) / 4096.;
    EXPECT_DOUBLE_EQ(bo.neutrality_target(), target);
    for (double q : bo.charges())
        EXPECT_NEAR(q, target / 2, 1e-12);
}
TEST(ConstPotBO, AddElectrodeChargeRejectsNonfiniteTarget) {
    ConstPotBO bo(2);
    EXPECT_THROW(
        bo.add_electrode_charge(1, std::numeric_limits<double>::quiet_NaN()),
        std::invalid_argument);
    EXPECT_THROW(bo.electrode_potential(0), std::out_of_range);
}

TEST(ConstPotBO, BuildRejectsAmbiguousOrUnmatchedTypes) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(32);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_charge)[i] = 0;
        f.span(kAtom_x)[i] = f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = i;
    }
    StreamDeviceInput input(f);
    atv_test::check_electrode_types<ConstPotBO>(
        cuda::BuildContext{input.context, input.frame});
}

TEST(ConstPotBO, BuildRejectsCoincidentSites) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(32);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 1;
    }
    StreamDeviceInput input(f);
    ConstPotBO bo(1);
    bo.add_electrode(1, .5);
    EXPECT_THROW(bo.build({input.context, input.frame}), std::runtime_error);
}

TEST(ConstPotBO, OnRetrieveReportsFirstBadStepAndSuppressesPublication) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_charge)[i] = 7;
        f.span(kAtom_x)[i] = i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
    }
    StreamDeviceInput input(f);
    ConstPotBO bo(1);
    bo.add_electrode_charge(1, 1);
    bo.rebuild_matrix_every_step = true;
    bo.build({input.context, input.frame});
    auto& a = input.frame.atoms;
    ATV_CUDA_CHECK(cudaMemsetAsync(a.x + 1, 0, sizeof(*a.x), input.stream));
    bo.launch({input.context, input.frame, 0, 7});
    ATV::cuda::pos_t restored = 1;
    ATV_CUDA_CHECK(cudaMemcpyAsync(a.x + 1, &restored, sizeof(restored),
                                   cudaMemcpyHostToDevice, input.stream));
    bo.launch({input.context, input.frame, 0, 8});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    try {
        bo.on_retrieve({input.context, input.frame});
        FAIL() << "lost singular factorization";
    } catch (const std::runtime_error& err) {
        EXPECT_NE(std::string(err.what()).find("step 7"), std::string::npos);
    }
    ATV::cuda::force_t q[2];
    ATV_CUDA_CHECK(cudaMemcpy(q, a.charge, sizeof(q), cudaMemcpyDeviceToHost));
    EXPECT_EQ(q[0], 7);
    EXPECT_EQ(q[1], 7);
}
} // namespace
