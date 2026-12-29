/// @file tests/cuda/device/test_allocation.cu
/// @brief Unit tests of cuda/device/allocation.cuh: the free function
///        `device_malloc` and the class `AllocationScope`.

#include <gtest/gtest.h>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"

using namespace ATV;

TEST(Allocation, DeviceMallocCountsIntoOpenScope)
{
    double* outside = nullptr;
    ATV_CUDA_CHECK(cuda::device_malloc(&outside, 64)); // no scope: uncounted
    cuda::AllocationTally tally;
    double* a = nullptr;
    int* b = nullptr;
    {
        const cuda::AllocationScope scope(tally);
        ATV_CUDA_CHECK(cuda::device_malloc(&a, 3 * sizeof(double)));
        ATV_CUDA_CHECK(cuda::device_malloc(&b, 5 * sizeof(int)));
    }
    EXPECT_NE(a, nullptr);
    EXPECT_NE(b, nullptr);
    EXPECT_EQ(tally.count, 2u);
    EXPECT_EQ(tally.bytes, 3 * sizeof(double) + 5 * sizeof(int));
    cudaFree(outside);
    cudaFree(a);
    cudaFree(b);
}

TEST(AllocationScope, DestructorAddsTallyToInterruptedScope)
{
    cuda::AllocationTally outer;
    cuda::AllocationTally inner;
    char* p = nullptr;
    char* q = nullptr;
    {
        const cuda::AllocationScope outer_scope(outer);
        ATV_CUDA_CHECK(cuda::device_malloc(&p, 100));
        {
            const cuda::AllocationScope inner_scope(inner);
            ATV_CUDA_CHECK(cuda::device_malloc(&q, 28));
        }
    }
    EXPECT_EQ(inner.count, 1u);
    EXPECT_EQ(inner.bytes, 28u);
    // Inclusive, like a nested driver's time: the outer scope sees both.
    EXPECT_EQ(outer.count, 2u);
    EXPECT_EQ(outer.bytes, 128u);
    cudaFree(p);
    cudaFree(q);
}
