/// @file tests/cuda/dynamics/test_fix_rattle.cu
/// @brief Unit tests of `cuda::md::FixRattle` (cuda/dynamics/fix_rattle.cuh): one MD step
///        against the CPU class (X-H bonds, with rigid H-C-H angles under
///        Nose-Hoover, and under a ramped NPT integrator), and the
///        constraint fault of an unconverged cluster where the CPU twin
///        throws.
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>

#include "atomiverse/cpu/dynamics/fix_rattle.h"
#include "atomiverse/cuda/dynamics/fix_rattle.cuh"
#include "cuda/dynamics/md_parity_helpers.h"

TEST(FixRattle, LaunchMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("RattleXH");
}

TEST(FixRattle,
     LaunchWithAngleConstraintsUnderNoseHooverMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("RattleXHAngles");
}

TEST(FixRattle, LaunchUnderRampedNptMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("RattleNPTRamp");
}

TEST(FixRattle, LaunchRaisesConstraintFaultWhereCpuThrowsOnUnconvergedCluster) {
    atv_test::dynamics::expect_unconverged_cluster_faults_like_cpu<
        ATV::cpu::md::FixRattle, ATV::cuda::md::FixRattle>();
}
