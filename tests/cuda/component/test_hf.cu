/// @file tests/cuda/component/test_hf.cu
/// @brief cuda::HF tag capability probes.
///
/// Instantiates the tag only — no device work.

#include <gtest/gtest.h>

#include "atomiverse/cuda/component/hf.cuh"

TEST(HF, ProvidesEnergyReturnsTrue)
{
    struct Tag : ATV::cuda::HF
    {
    };
    EXPECT_TRUE(Tag{}.provides_energy());
}

TEST(HF, ProvidesForceReturnsTrue)
{
    struct Tag : ATV::cuda::HF
    {
    };
    EXPECT_TRUE(Tag{}.provides_force());
}
