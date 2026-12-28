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
#include "cpu/dynamics/constraint_virial_helpers.h"
#include "cuda/dynamics/md_parity_helpers.h"
#include "cuda/dynamics/noise_helpers.h"

TEST(FixRattle, LaunchMatchesCpuAfterOneMdStep) { atv_test::dynamics::expect_one_step_matches_cpu("RattleXH"); }

TEST(FixRattle, LaunchWithAngleConstraintsUnderNoseHooverMatchesCpuAfterOneMdStep)
{
    atv_test::dynamics::expect_one_step_matches_cpu("RattleXHAngles");
}

TEST(FixRattle, LaunchUnderRampedNptMatchesCpuAfterOneMdStep)
{
    atv_test::dynamics::expect_one_step_matches_cpu("RattleNPTRamp");
}

TEST(FixRattle, LaunchRaisesConstraintFaultWhereCpuThrowsOnUnconvergedCluster)
{
    atv_test::dynamics::expect_unconverged_cluster_faults_like_cpu<ATV::cpu::md::FixRattle, ATV::cuda::md::FixRattle>();
}

namespace
{
using namespace ATV;
using Rattle = ATV::cuda::md::FixRattle;

TEST(FixRattle, BuildProjectsInitialStateWithoutDriftImpulse)
{
    auto host = atv_test::dynamics::rotor(0);
    host.span(kAtom_x)[0] = 6.125;
    host.span(kAtom_x)[1] = 5;
    for (auto key : {kAtom_y, kAtom_z})
        host.span(key)[0] = host.span(key)[1] = 5;
    host.span(kAtom_vx)[0] = 1;
    host.span(kAtom_vy)[1] = -0.25;
    atv_test::dynamics::StreamDeviceInput input(host);
    const ATV::cuda::geom_t cell[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    input.context.host_box.assign_cell(cell);
    cpu::Frame expected(host);
    cpu::Context context;
    context.md.setup_only = true;
    cpu::md::FixRattle reference(0.1);
    reference.constrain_bond(0, 1);
    reference.build({context, expected});

    input.context.md.setup_only = true;
    Rattle fix(0.1);
    fix.constrain_bond(0, 1);
    fix.build({input.context, input.frame});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    fix.destroy({input.context, input.frame});
    ATV::cuda::to_cpu(input.frame, host);
    constexpr double tol = 10 * Rattle::default_tolerance();
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
    {
        for (int i : {0, 1})
            EXPECT_NEAR(host.span(key)[i], expected.span(key)[i], tol);
    }
    EXPECT_NEAR(host.span(kAtom_x)[0], 6.03125, tol);
    EXPECT_NEAR(host.span(kAtom_x)[1], 5.03125, tol);
    for (int i : {0, 1})
        EXPECT_NEAR(host.span(kAtom_vx)[i], 0.25, tol);
    EXPECT_EQ(host.span(kAtom_vy)[1], -0.25);
}

TEST(FixRattle, BuildProjectsBothEndsOfAMultiblockChain)
{
    // 513 disjoint rows in each color, with a shared endpoint between
    // consecutive colors. Perturb opposite ends in different colors.
    constexpr int n = 1027;
    cpu::Frame host(n);
    host.box = cpu::Box::cubic(1024);
    for (int i = 0; i < n; ++i)
    {
        host.span(kAtom_tag)[i] = i + 1;
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_x)[i] = 2 + ((i + 1) / 2) % 2;
        host.span(kAtom_y)[i] = 2 + (i / 2) % 2;
        host.span(kAtom_z)[i] = 2;
    }
    host.span(kAtom_x)[0] -= .125;
    host.span(kAtom_y)[n - 1] += .125;
    host.span(kAtom_vx)[0] = 1;
    host.span(kAtom_vy)[n - 1] = -1;
    host.clear_tag_index();
    host.rebuild_tag_index(0, n);
    for (int i = 1; i < n; ++i)
        host.add_bond(i, i + 1, 0);
    atv_test::dynamics::StreamDeviceInput input(host);
    const ATV::cuda::geom_t cell[9] = {1024, 0, 0, 0, 1024, 0, 0, 0, 1024};
    input.context.host_box.assign_cell(cell);
    input.context.md.setup_only = true;
    Rattle fix(.1);
    fix.constrain_bond(0, 1);
    fix.build({input.context, input.frame});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    fix.destroy({input.context, input.frame});
    ATV::cuda::to_cpu(input.frame, host);
    for (int i = 1; i < n; ++i)
    {
        const double x = host.span(kAtom_x)[i] - host.span(kAtom_x)[i - 1];
        const double y = host.span(kAtom_y)[i] - host.span(kAtom_y)[i - 1];
        const double vx = host.span(kAtom_vx)[i] - host.span(kAtom_vx)[i - 1];
        const double vy = host.span(kAtom_vy)[i] - host.span(kAtom_vy)[i - 1];
        EXPECT_NEAR(x * x + y * y, 1, Rattle::default_tolerance()) << i;
        EXPECT_NEAR(x * vx + y * vy, 0, Rattle::default_tolerance()) << i;
    }
}

TEST(FixRattle, BuildPreservesIncomingVelocityForFirstDrift)
{
    auto host = atv_test::dynamics::rotor(0);
    host.span(kAtom_vx)[0] = 1;
    atv_test::dynamics::StreamDeviceInput input(host);
    Rattle fix(0.1);
    fix.constrain_bond(0, 1);
    fix.build({input.context, input.frame});
    fix.destroy({input.context, input.frame});
    ATV::cuda::to_cpu(input.frame, host);
    EXPECT_EQ(host.span(kAtom_vx)[0], 1);
    EXPECT_EQ(host.span(kAtom_vx)[1], 0);
}

TEST(FixRattle, BuildRejectsSharedAtomAcrossObservers)
{
    cpu::Frame host(4);
    host.box = cpu::Box::cubic(10);
    for (int i = 0; i < 4; ++i)
    {
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_x)[i] = i + 1;
    }
    host.rebuild_tag_index(0, 4);
    host.add_bond(0, 1, 0);
    host.add_bond(2, 3, 1);
    host.add_bond(1, 2, 2);
    atv_test::dynamics::StreamDeviceInput input(host);
    auto& ctx = input.context;
    Rattle first(0.1);
    Rattle second(0.1);
    Rattle bridge(0.1);
    first.constrain_bond(0, 1);
    second.constrain_bond(1, 1);
    bridge.constrain_bond(2, 1);
    first.build({ctx, input.frame});
    second.build({ctx, input.frame});
    first.build({ctx, input.frame});
    EXPECT_THROW(bridge.build({ctx, input.frame}), std::invalid_argument);
    bridge.destroy({ctx, input.frame});
    first.destroy({ctx, input.frame});
    EXPECT_EQ(ctx.md.rattle, &second);
    second.destroy({ctx, input.frame});
    bridge.build({ctx, input.frame});
    bridge.destroy({ctx, input.frame});
    EXPECT_EQ(ctx.md.rattle, nullptr);
    EXPECT_EQ(ctx.md.shake, nullptr);
}
} // namespace
