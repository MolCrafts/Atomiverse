/// @file tests/cuda/dynamics/test_gear_pc.cu
/// @brief Unit tests of `cuda::md::GearPC` (cuda/dynamics/gear_pc.cuh): the
///        mass check before the upload.
#include <gtest/gtest.h>

#include "atomiverse/cuda/dynamics/gear_pc.cuh"
#include "cuda/dynamics/mass_check.h"

TEST(GearPC, CheckFrameRefusesUnusableMass) {
    atv_test::dynamics::expect_mass_check(ATV::cuda::md::GearPC{1.0},
                                          /*accepts_sites=*/false);
}
