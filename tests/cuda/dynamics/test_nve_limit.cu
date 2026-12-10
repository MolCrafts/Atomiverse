/// @file tests/cuda/dynamics/test_nve_limit.cu
/// @brief Unit tests of `cuda::md::NVELimit` (cuda/dynamics/nve_limit.cuh): one
///        MD step against the CPU class in every units style.
#include <gtest/gtest.h>

#include "atomiverse/cuda/dynamics/nve_limit.cuh"
#include "cuda/dynamics/md_parity_helpers.h"

TEST(NVELimit, LaunchMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("NVELimit");
}
