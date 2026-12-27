#include "../../../../src/cuda/gpw/internal/eigen_commit.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include <gtest/gtest.h>

namespace {
using ATV::cuda::gpw::internal::commit_eigen;
using ATV::cuda::gpw::internal::latch_info;
using ATV::cuda::gpw::internal::ScfControl;

TEST(EigenCommit, LatchInfoPreservesFirstSolverFailure) {
    struct State {
        ScfControl control{};
        int first = 2, second = 7;
    } host, *device;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&device, sizeof(State)));
    ATV_CUDA_CHECK(
        cudaMemcpy(device, &host, sizeof(host), cudaMemcpyHostToDevice));
    latch_info<<<1, 1>>>(&device->control, &device->first);
    latch_info<<<1, 1>>>(&device->control, &device->second);
    ATV_CUDA_CHECK(
        cudaMemcpy(&host, device, sizeof(host), cudaMemcpyDeviceToHost));
    EXPECT_EQ(host.control.error, host.first);
    ATV_CUDA_CHECK(cudaFree(device));
}

TEST(EigenCommit, CommitEigenKeepsAcceptedStateAfterFailure) {
    struct State {
        ScfControl control{};
        double trial[3] = {4., 5., 6.};
        double accepted[3] = {1., 2., 3.};
    } host, *device;
    host.control.error = 1;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&device, sizeof(State)));
    ATV_CUDA_CHECK(
        cudaMemcpy(device, &host, sizeof(host), cudaMemcpyHostToDevice));
    auto* trial = device->trial;
    auto* accepted = device->accepted;
    commit_eigen<<<1, 1>>>(&device->control, 1, 1, trial, trial + 1, trial + 2,
                           accepted, accepted + 1, accepted + 2);
    ATV_CUDA_CHECK(
        cudaMemcpy(&host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(host.accepted[i], i + 1.);
    ATV_CUDA_CHECK(cudaFree(device));
}
} // namespace
