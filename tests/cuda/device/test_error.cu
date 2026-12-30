/// @file tests/cuda/device/test_error.cu
/// @brief Unit tests of the CUDA error check (cuda/device/error.cuh).
#include "atomiverse/cuda/device/error.cuh"
#include <gtest/gtest.h>
#include <stdexcept>

// A failed call stays this thread's last CUDA error until it is read. The
// check that follows the next kernel launch would report it a second time.
TEST(Error, CheckLeavesNoLastErrorBehindAfterThrowing)
{
    int devices = 0;
    ASSERT_EQ(cudaGetDeviceCount(&devices), cudaSuccess);
    EXPECT_THROW(ATV_CUDA_CHECK(cudaSetDevice(devices)), std::runtime_error);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}
