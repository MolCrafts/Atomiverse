/// @file tests/cuda/dynamics/test_fix_shake.cu
/// @brief Unit tests of `cuda::md::FixShake` (cuda/dynamics/fix_shake.cuh): one MD step
///        against the CPU class (X-H bonds, with rigid H-C-H angles, and
///        under a ramped NPT integrator), and the constraint fault of an
///        unconverged cluster where the CPU twin throws.
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>

#include "atomiverse/cpu/dynamics/fix_shake.h"
#include "atomiverse/cuda/dynamics/fix_shake.cuh"
#include "cuda/dynamics/md_parity_helpers.h"

TEST(FixShake, LaunchMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("ShakeXH");
}

TEST(FixShake, LaunchWithAngleConstraintsMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("ShakeXHAngles");
}

TEST(FixShake, LaunchUnderRampedNptMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("ShakeNPTRamp");
}

TEST(FixShake, LaunchRaisesConstraintFaultWhereCpuThrowsOnUnconvergedCluster) {
    atv_test::dynamics::expect_unconverged_cluster_faults_like_cpu<
        ATV::cpu::md::FixShake, ATV::cuda::md::FixShake>();
}
