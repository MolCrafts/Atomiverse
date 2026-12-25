/// @file tests/cuda/dynamics/test_fix_freeze.cu
/// @brief Component projections on reordered device rows.
#include "atomiverse/cpu/dynamics/fix_freeze.h"
#include "atomiverse/cuda/dynamics/fix_freeze.cuh"
#include "atomiverse/cuda/frame/force_codec.h"
#include "cuda/dynamics/noise_helpers.h"

namespace {
using namespace ATV;
using ATV::cuda::md::FixFreeze;
using atv_test::dynamics::StreamDeviceInput;

TEST(FixFreeze, DefaultBindingsMatchCpu) {
    const auto expected = cpu::md::FixFreeze(1).default_bindings();
    const auto actual = FixFreeze(1).default_bindings();
    ASSERT_EQ(expected.size(), 3u);
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(actual[i].kind, expected[i].kind);
        EXPECT_EQ(actual[i].phase, expected[i].phase);
        EXPECT_EQ(actual[i].order, expected[i].order);
    }
}

TEST(FixFreeze, BuildRejectsDistributedRows) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    std::fill_n(f.span(kAtom_mass).data(), 2, 1);
    StreamDeviceInput input(f);
    FixFreeze wall(1);
    auto partition = input.frame;
    partition.n_ghost_ = 1;
    EXPECT_THROW(wall.build({input.context, partition}), std::runtime_error);
    partition.n_ghost_ = 0;
    partition.n_local_ = 1;
    EXPECT_THROW(wall.build({input.context, partition}), std::runtime_error);
    partition.n_local_ = 2;
    partition.row_counts = partition.atoms.type;
    EXPECT_THROW(wall.build({input.context, partition}), std::runtime_error);
}

TEST(FixFreeze, CountConstraintsByTypeLeavesUnselectedTypesAlone) {
    cpu::Frame f(3);
    f.span(kAtom_type)[0] = f.span(kAtom_type)[2] = 1;
    f.span(kAtom_type)[1] = 0;
    std::vector<BigInt> counts{2};
    FixFreeze(1).count_constraints_by_type(f, counts);
    EXPECT_EQ(counts, (std::vector<BigInt>{2, 6}));
    FixFreeze(3).count_constraints_by_type(f, counts);
    EXPECT_EQ(counts, (std::vector<BigInt>{2, 6}));
}

TEST(FixFreeze, InitializeForcesProjectsOnlyWallRows) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_type)[i] = i;
    }
    StreamDeviceInput input(f);
    FixFreeze wall(1);
    wall.build({input.context, input.frame});
    ATV::cuda::fixed_t forces[2];
    // Half a coarse tick exercises the residual word in double precision.
    ASSERT_TRUE(ATV::cuda::encode_force(17.0 + 0x1p-33, forces[0]));
    ASSERT_TRUE(ATV::cuda::encode_force(23.0 + 0x1p-33, forces[1]));
    auto& a = input.frame.atoms;
    for (auto axis : {a.fx, a.fy, a.fz})
        ATV_CUDA_CHECK(cudaMemcpyAsync(axis, forces, sizeof(forces),
                                       cudaMemcpyHostToDevice, input.stream));
    wall.initialize_forces(
        {input.context, input.frame, slot_of(md::Phase::post_force), 0});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    for (auto axis : {a.fx, a.fy, a.fz}) {
        ATV::cuda::fixed_t result[2];
        ATV_CUDA_CHECK(
            cudaMemcpy(result, axis, sizeof(result), cudaMemcpyDeviceToHost));
        EXPECT_EQ(result[0], forces[0]);
        EXPECT_EQ(result[1], ATV::cuda::fixed_t{});
    }
}

TEST(FixFreeze, LaunchFinalIntegrateProjectsOnlyVelocityLikeCpu) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_type)[i] = i;
    }
    StreamDeviceInput input(f);
    FixFreeze gpu(1);
    gpu.build({input.context, input.frame});
    cpu::Context ctx;
    cpu::md::FixFreeze cpu_wall(1);
    cpu_wall.build({ctx, f});

    // A late kick can change wall velocities even after force projection.
    // Only post_integrate may restore positions.
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz}) {
        f.span(key)[0] = 0.75;
        f.span(key)[1] = 0.25;
    }
    ATV::cuda::update_inputs(f, input.frame,
                             InputChange::Geometry | InputChange::Velocity);
    const auto phase = slot_of(md::Phase::final_integrate);
    cpu_wall.launch({ctx, f, phase, 1});
    gpu.launch({input.context, input.frame, phase, 1});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    auto actual = f;
    ATV::cuda::to_cpu(input.frame, actual);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
        for (int i = 0; i < 2; ++i)
            EXPECT_EQ(actual.span(key)[i], f.span(key)[i]);
}

TEST(FixFreeze, LaunchPreservesStateAfterForceFault) {
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_type)[0] = 1;
    StreamDeviceInput input(f);
    FixFreeze wall(1);
    wall.build({input.context, input.frame});
    ATV::cuda::ForceFault fault;
    fault.kinds = ATV::cuda::ForceFault::kConversion;
    fault.row = 0;
    ATV::cuda::mixed_t v = 2;
    auto& frame = input.frame;
    ATV_CUDA_CHECK(cudaMemcpyAsync(frame.force_fault, &fault, sizeof(fault),
                                   cudaMemcpyHostToDevice, input.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(frame.atoms.vx, &v, sizeof(v),
                                   cudaMemcpyHostToDevice, input.stream));
    wall.launch({input.context, frame, slot_of(md::Phase::final_integrate), 7});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV_CUDA_CHECK(
        cudaMemcpy(&v, frame.atoms.vx, sizeof(v), cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(&fault, frame.force_fault, sizeof(fault),
                              cudaMemcpyDeviceToHost));
    EXPECT_EQ(v, 2);
    EXPECT_EQ(fault.kinds, ATV::cuda::ForceFault::kConversion);
    EXPECT_EQ(fault.step, 7);
}

TEST(FixFreeze, LaunchRestoresReorderedRowsLikeCpu) {
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(10);
    constexpr TagInt tags[] = {93, 7, 41};
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = tags[i];
        f.span(kAtom_type)[i] = i == 1 ? 0 : 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = 1 + i + 0x1p-30;
        f.span(kAtom_y)[i] = 4 + i + 0x1p-31;
        f.span(kAtom_z)[i] = 7 + i - 0x1p-29;
    }
    StreamDeviceInput original(f);
    FixFreeze gpu(1);
    gpu.build({original.context, original.frame});
    ATV_CUDA_CHECK(cudaStreamSynchronize(original.stream));
    cpu::Context ctx;
    cpu::md::FixFreeze cpu_wall(1);
    cpu_wall.build({ctx, f});
    constexpr TagInt reordered[] = {41, 93, 7};
    ASSERT_TRUE(f.restore_import_order(reordered, 3));
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
        std::fill_n(f.span(key).data(), 3, 0.25);
    StreamDeviceInput moved(f);
    const auto phase = slot_of(md::Phase::post_integrate);
    cpu_wall.launch({ctx, f, phase, 1});
    gpu.launch({moved.context, moved.frame, phase, 1});
    ATV_CUDA_CHECK(cudaStreamSynchronize(moved.stream));
    auto actual = f;
    ATV::cuda::to_cpu(moved.frame, actual);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
        for (int i = 0; i < 3; ++i)
            EXPECT_EQ(actual.span(key)[i],
                      static_cast<ATV::cuda::mixed_t>(f.span(key)[i]));
}

TEST(FixFreeze, LaunchFaultsOnUnknownFrozenTag) {
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_tag)[0] = 41;
    StreamDeviceInput input(f);
    FixFreeze wall(1);
    wall.build({input.context, input.frame});
    const std::int64_t other = 42;
    ATV_CUDA_CHECK(cudaMemcpyAsync(input.frame.atoms.tag, &other, sizeof(other),
                                   cudaMemcpyHostToDevice, input.stream));
    wall.launch(
        {input.context, input.frame, slot_of(md::Phase::post_integrate), 1});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    EXPECT_THROW(ATV::cuda::throw_if_force_fault(input.frame),
                 std::runtime_error);
}

TEST(FixFreeze, InvalidateInputsPreservesOriginalSnapshot) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_type)[i] = i;
        f.span(kAtom_x)[i] = 2 + i;
    }
    StreamDeviceInput input(f);
    FixFreeze wall(1);
    wall.build({input.context, input.frame});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_x)[i] = 5;
        f.span(kAtom_vx)[i] = 1;
    }
    const auto changes = InputChange::Geometry | InputChange::Velocity;
    ATV::cuda::update_inputs(f, input.frame, changes);
    wall.invalidate_inputs(changes, {input.context, input.frame});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, f);
    EXPECT_EQ(f.span(kAtom_x)[1], 3);
    EXPECT_EQ(f.span(kAtom_vx)[1], 0);
    EXPECT_EQ(f.span(kAtom_x)[0], 5);
    EXPECT_EQ(f.span(kAtom_vx)[0], 1);
}
} // namespace
