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
#include "cpu/dynamics/constraint_virial_helpers.h"
#include "cuda/dynamics/md_parity_helpers.h"
#include "cuda/dynamics/noise_helpers.h"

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

TEST(FixShake, ConstructorEnforcesIntegrationPrecisionFloor) {
    using Shake = ATV::cuda::md::FixShake;
    EXPECT_NO_THROW((Shake{0.1, Shake::precision_tolerance_floor()}));
    if constexpr (Shake::precision_tolerance_floor() > 1e-8)
        EXPECT_THROW((Shake{0.1, 1e-8}), std::invalid_argument);
    else
        EXPECT_NO_THROW((Shake{0.1, 1e-8}));
}

TEST(FixShake, LaunchRepairsVelocityChangeBeforeDrift) {
    using namespace ATV;
    using Shake = ATV::cuda::md::FixShake;
    // Initially at rest, with no reaction. Give only the lighter atom
    // an outward velocity before the drift.
    auto host = atv_test::dynamics::rotor(0);
    host.span(kAtom_x)[0] = 6;
    host.span(kAtom_x)[1] = 5;
    for (auto key : {kAtom_y, kAtom_z})
        host.span(key)[0] = host.span(key)[1] = 5;
    host.span(kAtom_vx)[0] = 1;
    atv_test::dynamics::StreamDeviceInput input(host);
    input.context.units = units::from_style("lj");
    const ATV::cuda::geom_t cell[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    input.context.host_box.assign_cell(cell);
    Shake shake(0.1);
    shake.constrain_bond(0, 1);
    shake.build({input.context, input.frame});
    shake.launch(
        {input.context, input.frame, slot_of(md::Phase::initial_integrate), 1});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    shake.destroy({input.context, input.frame});
    ATV::cuda::to_cpu(input.frame, host);
    // Equal and opposite impulses retain the mass-weighted COM velocity.
    for (int i = 0; i < 2; ++i)
        EXPECT_NEAR(host.span(kAtom_vx)[i], 0.25,
                    10 * Shake::default_tolerance());
}
