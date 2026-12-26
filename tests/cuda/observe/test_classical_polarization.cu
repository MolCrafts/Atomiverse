#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/observe/classical_polarization.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/observe/classical_polarization.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <gtest/gtest.h>
#include <utility>

using namespace ATV;

TEST(ClassicalPolarization, LaunchMatchesCpuAfterEmptyFrameGrows) {
    ATV::cuda::Context runtime;
    ATV::cuda::Frame empty{};
    const ATV::cuda::geom_t cell[] = {8, 0, 0, 0, 12, 0, 0, 0, 16};
    runtime.host_box.assign_cell(cell);
    ATV::cuda::md::ClassicalPolarization observer;
    observer.build({runtime, empty});
    observer.launch({runtime, empty, 0, 0});
    observer.on_retrieve({runtime, empty});
    for (double v : observer.P())
        EXPECT_EQ(v, 0);
    cpu::Frame host(513);
    host.box = cpu::Box::orthorhombic(8, 12, 16);
    for (int i = 0; i < 513; ++i) {
        host.span(kAtom_tag)[i] = i + 1;
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_charge)[i] = i % 2 ? -.5 : 1;
        host.span(kAtom_x)[i] = 1;
        host.span(kAtom_y)[i] = 2;
        host.span(kAtom_z)[i] = 3;
        for (int d = 0; d < 3; ++d)
            host.span(kAtom_image)(i, d) = d - 1;
    }
    auto device = cpu::to_cuda(host);
    observer.invalidate_inputs(InputChange::Identity, {runtime, device});
    observer.launch({runtime, device, 0, 0});
    observer.on_retrieve({runtime, device});
    cpu::Context ctx;
    cpu::md::ClassicalPolarization ref;
    ref.launch({ctx, host, 0, 0});
    EXPECT_EQ(observer.dipole(), ref.dipole());
    EXPECT_EQ(observer.P(), ref.P());
    // Reusing the accumulator without retrieval must not double the dipole.
    observer.launch({runtime, device, 0, 1});
    observer.launch({runtime, device, 0, 2});
    observer.on_retrieve({runtime, device});
    EXPECT_EQ(observer.dipole(), ref.dipole());
    EXPECT_EQ(observer.P(), ref.P());
    auto copy = observer;
    EXPECT_EQ(copy.P(), ref.P());
    copy.build({runtime, empty});
    copy.launch({runtime, empty, 0, 0});
    auto moved = std::move(copy);
    copy.destroy({runtime, empty});
    moved.on_retrieve({runtime, empty});
    for (double v : moved.P())
        EXPECT_EQ(v, 0);
    moved.destroy({runtime, empty});
    observer.on_retrieve({runtime, device});
    EXPECT_EQ(observer.P(), ref.P());
    // A valid later sample must not mask a failed device-side deformation.
    ATV::cuda::Box* resident = nullptr;
    ASSERT_EQ(cudaMalloc(&resident, sizeof(*resident)), cudaSuccess);
    ASSERT_EQ(cudaMemset(resident, 0, sizeof(*resident)), cudaSuccess);
    runtime.host_box.resident = resident;
    observer.launch({runtime, empty, 0, 0});
    runtime.host_box.resident = nullptr;
    observer.launch({runtime, empty, 0, 1});
    EXPECT_THROW(observer.on_retrieve({runtime, empty}), std::runtime_error);
    EXPECT_EQ(cudaFree(resident), cudaSuccess);
    observer.launch({runtime, empty, 0, 2});
    EXPECT_NO_THROW(observer.on_retrieve({runtime, empty}));
    observer.destroy({runtime, device});
    ATV::cuda::destroy(device);
}

TEST(ClassicalPolarization, BuildRejectsInvalidCell) {
    ATV::cuda::Context runtime;
    ATV::cuda::Frame empty{};
    ATV::cuda::md::ClassicalPolarization observer;
    runtime.host_box.cell[0] = 0;
    EXPECT_THROW(observer.build({runtime, empty}), std::runtime_error);
    runtime.host_box.ortho = false;
    EXPECT_THROW(observer.build({runtime, empty}), std::runtime_error);
}
