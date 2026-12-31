#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/observe/classical_polarization.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/observe/classical_polarization.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>
#include <gtest/gtest.h>
#include <utility>

namespace ATV
{

namespace
{
class ClassicalPolarization : public ::testing::Test
{
  public:
    ATV::cuda::Context runtime;
    ATV::cuda::Frame empty{};
    ATV::cuda::md::ClassicalPolarization observer;
    cpu::Frame host{513};
    ATV::cuda::Frame device;
    cpu::md::ClassicalPolarization ref;
    void SetUp() override
    {
        const ATV::cuda::geom_t cell[] = {8, 0, 0, 0, 12, 0, 0, 0, 16};
        runtime.host_box.assign_cell(cell);
        host.box = cpu::Box::orthorhombic(8, 12, 16);
        for (int i = 0; i < 513; ++i)
        {
            host.span(kAtom_tag)[i] = i + 1;
            host.span(kAtom_mass)[i] = 1;
            host.span(kAtom_charge)[i] = i % 2 ? -.5 : 1;
            host.span(kAtom_x)[i] = 1;
            host.span(kAtom_y)[i] = 2;
            host.span(kAtom_z)[i] = 3;
            // Opposite image shifts cancel across blocks on all axes.
            const int shift = i == 512 ? 0 : (i < 256 ? 4096 : -4096);
            for (int d = 0; d < 3; ++d)
                host.span(kAtom_image)(i, d) = d - 1 + shift;
        }
        device = cpu::to_cuda(host);
        cpu::Context ctx;
        ref.launch({ctx, host, 0, 0});
    }
    void TearDown() override
    {
        observer.destroy({runtime, empty});
        ATV::cuda::destroy(device);
    }
};
} // namespace

TEST_F(ClassicalPolarization, LaunchReturnsZeroForEmptyFrame)
{
    observer.build({runtime, empty});
    observer.launch({runtime, empty, 0, 0});
    observer.on_retrieve({runtime, empty});
    for (double v : observer.P())
        EXPECT_EQ(v, 0);
}

TEST_F(ClassicalPolarization, LaunchMatchesCpuAfterEmptyFrameGrows)
{
    observer.build({runtime, empty});
    observer.launch({runtime, empty, 0, 0});
    observer.invalidate_inputs(InputChange::Identity, {runtime, device});
    observer.launch({runtime, device, 0, 0});
    observer.on_retrieve({runtime, device});
    EXPECT_EQ(observer.dipole(), ref.dipole());
    EXPECT_EQ(observer.P(), ref.P());
    // Reusing the accumulator without retrieval must not double the dipole.
    observer.launch({runtime, device, 0, 1});
    observer.launch({runtime, device, 0, 2});
    observer.on_retrieve({runtime, device});
    EXPECT_EQ(observer.dipole(), ref.dipole());
    EXPECT_EQ(observer.P(), ref.P());
}

TEST_F(ClassicalPolarization, ConstructorCopyKeepsSampleAndOwnsSeparateStorage)
{
    observer.build({runtime, device});
    observer.launch({runtime, device, 0, 0});
    observer.on_retrieve({runtime, device});
    auto copy = observer;
    EXPECT_EQ(copy.P(), ref.P());
    copy.build({runtime, empty});
    copy.launch({runtime, empty, 0, 0});
    copy.on_retrieve({runtime, empty});
    copy.destroy({runtime, empty});
    observer.on_retrieve({runtime, device});
    EXPECT_EQ(observer.P(), ref.P());
}

TEST_F(ClassicalPolarization, DestroyPreservesOtherRuntimePendingSample)
{
    ATV::cuda::Context other;
    other.host_box = runtime.host_box;
    observer.build({runtime, device});
    observer.launch({runtime, device, 0, 0});
    observer.build({other, empty});
    observer.launch({other, empty, 0, 0});
    observer.destroy({other, empty});
    observer.on_retrieve({runtime, device});
    EXPECT_EQ(observer.P(), ref.P());
}

TEST_F(ClassicalPolarization, ConstructorMoveTransfersPendingSample)
{
    observer.build({runtime, device});
    observer.launch({runtime, device, 0, 0});
    observer.on_retrieve({runtime, device});
    auto copy = observer;
    copy.build({runtime, empty});
    copy.launch({runtime, empty, 0, 0});
    auto moved = std::move(copy);
    // NOLINTNEXTLINE(bugprone-use-after-move): a moved-from observer must still accept this call
    copy.destroy({runtime, empty});
    moved.on_retrieve({runtime, empty});
    for (double v : moved.P())
        EXPECT_EQ(v, 0);
    moved.destroy({runtime, empty});
}

TEST_F(ClassicalPolarization, OnRetrieveReportsTransientVolumeFailureOnce)
{
    observer.build({runtime, empty});
    // A valid later sample must not mask a failed device-side deformation.
    ATV::cuda::Box* resident = nullptr;
    ASSERT_EQ(cudaMalloc(&resident, sizeof(*resident)), cudaSuccess);
    const ATV::cuda::Box zero{};
    ASSERT_EQ(cudaMemcpy(resident, &zero, sizeof(zero), cudaMemcpyHostToDevice), cudaSuccess);
    runtime.host_box.resident = resident;
    observer.launch({runtime, empty, 0, 0});
    runtime.host_box.resident = nullptr;
    observer.launch({runtime, empty, 0, 1});
    EXPECT_THROW(observer.on_retrieve({runtime, empty}), std::runtime_error);
    EXPECT_EQ(cudaFree(resident), cudaSuccess);
    observer.launch({runtime, empty, 0, 2});
    EXPECT_NO_THROW(observer.on_retrieve({runtime, empty}));
}

TEST_F(ClassicalPolarization, BuildRejectsInvalidCell)
{
    runtime.host_box.cell[0] = 0;
    EXPECT_THROW(observer.build({runtime, empty}), std::runtime_error);
}

TEST_F(ClassicalPolarization, LaunchUsesLatestTiltForSignedImages)
{
    thrust::device_vector<ATV::cuda::Box> resident(1, runtime.host_box);
    runtime.host_box.resident = resident.data().get();
    observer.build({runtime, device});
    observer.launch({runtime, device, 0, 0});
    observer.on_retrieve({runtime, device});
    EXPECT_EQ(observer.dipole(), ref.dipole());

    const ATV::cuda::geom_t cell[] = {8, 2, -1, 0, 12, 2, 0, 0, 16};
    ATV::cuda::Box tilted{};
    tilted.assign_cell(cell);
    resident[0] = tilted;
    observer.launch({runtime, device, 0, 1});
    observer.on_retrieve({runtime, device});
    runtime.host_box.resident = nullptr;
    // Net charge 129, mean image (-1, 0, 1), wrapped position (1, 2, 3).
    constexpr double position[] = {-8, 4, 19};
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_EQ(observer.dipole()[d], 129 * position[d]);
        EXPECT_DOUBLE_EQ(observer.P()[d], 129 * position[d] / 1536);
    }
}

} // namespace ATV
