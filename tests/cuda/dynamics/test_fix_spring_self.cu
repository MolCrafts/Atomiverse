#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_spring_self.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/dynamics/fix_spring_self.cuh"
#include "atomiverse/cuda/frame/force_codec.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include <gtest/gtest.h>

using namespace ATV;

TEST(FixSpringSelf, LaunchMatchesCpuAfterPermutationAndCrossing) {
    constexpr int n = 517;
    cpu::Frame host(n);
    host.box = cpu::Box::cubic(16);
    for (int i = 0; i < n; ++i) {
        host.span(kAtom_tag)[i] = i + 1;
        host.span(kAtom_type)[i] = 1 + i % 2;
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_x)[i] = i % 13;
    }
    host.rebuild_tag_index(0, n);
    cpu::Context cpu_ctx;
    cpu::md::FixSpringSelf ref(2, "xz", 1);
    ref.build({cpu_ctx, host});
    ATV::cuda::Context runtime;
    const ATV::cuda::geom_t cell[] = {16, 0, 0, 0, 16, 0, 0, 0, 16};
    runtime.host_box.assign_cell(cell);
    auto device = cpu::to_cuda(host);
    ATV::cuda::md::FixSpringSelf spring(2, "xz", 1);
    spring.build({runtime, device});
    ATV::cuda::destroy(device);
    std::swap(host.span(kAtom_tag)[0], host.span(kAtom_tag)[1]);
    host.clear_tag_index();
    host.rebuild_tag_index(0, n);
    host.span(kAtom_image)(1, 0) = 1;
    host.span(kAtom_y)[1] = 3;
    host.span(kAtom_z)[1] = -2;
    device = cpu::to_cuda(host);
    spring.invalidate_inputs(InputChange::Identity, {runtime, device});
    ref.launch({cpu_ctx, host, 0, 1});
    spring.launch({runtime, device, 0, 1});
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    spring.on_retrieve({runtime, device});
    cpu::Frame result(n);
    ATV::cuda::to_cpu(device, result);
    EXPECT_EQ(result.meta.get(kEnergy), host.meta.get(kEnergy));
    EXPECT_EQ(spring.last_energy(), ref.last_energy());
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (int i = 0; i < n; ++i) {
            const double expected = host.span(key)[i];
            ATV::cuda::fixed_t encoded;
            ASSERT_TRUE(ATV::cuda::encode_force(expected, encoded));
            EXPECT_EQ(result.span(key)[i],
                      ATV::cuda::decode_force<double>(encoded));
            EXPECT_NEAR(result.span(key)[i], expected,
                        1e-9 * std::abs(expected));
        }
    spring.destroy({runtime, device});
    ATV::cuda::destroy(device);
}

TEST(FixSpringSelf, InvalidateInputsRejectsMissingSelectedTag) {
    cpu::Frame host(2);
    host.box = cpu::Box::cubic(16);
    host.span(kAtom_type)[0] = 1;
    host.span(kAtom_type)[1] = 2;
    ATV::cuda::Context runtime;
    auto device = cpu::to_cuda(host);
    ATV::cuda::md::FixSpringSelf spring(2, "xyz", 1);
    spring.build({runtime, device});
    ATV::cuda::destroy(device);
    host.span(kAtom_tag)[0] += 10;
    device = cpu::to_cuda(host);
    EXPECT_THROW(
        spring.invalidate_inputs(InputChange::Identity, {runtime, device}),
        std::runtime_error);
    spring.destroy({runtime, device});
    ATV::cuda::destroy(device);
}
