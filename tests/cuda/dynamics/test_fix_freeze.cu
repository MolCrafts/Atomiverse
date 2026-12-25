/// @file tests/cuda/dynamics/test_fix_freeze.cu
/// @brief Component projections on reordered device rows.
#include "atomiverse/cpu/dynamics/fix_freeze.h"
#include "atomiverse/cuda/dynamics/fix_freeze.cuh"
#include "cuda/dynamics/noise_helpers.h"

namespace {
using namespace ATV;
using ATV::cuda::md::FixFreeze;
using atv_test::dynamics::StreamDeviceInput;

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
