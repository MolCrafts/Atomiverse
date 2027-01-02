/// @file tests/cuda/dynamics/test_fix_rattle.cu
/// @brief Unit tests of `cuda::md::FixRattle` (cuda/dynamics/fix_rattle.cuh): one MD step
///        against the CPU class (X-H bonds, with rigid H-C-H angles under
///        Nose-Hoover, and under a ramped NPT integrator), and the
///        constraint fault of an unconverged cluster where the CPU twin
///        throws.
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "atomiverse/cpu/dynamics/fix_rattle.h"
#include "atomiverse/cuda/dynamics/fix_rattle.cuh"
#include "atomiverse/cuda/dynamics/fix_settle.cuh"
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

#ifndef ATV_GPU_HIP
TEST(FixRattle, BuildRechecksProjectionIndependenceOnResolvedRows)
{
    cpu::Frame host(5);
    host.box = cpu::Box::cubic(10);
    constexpr TagInt tags[] = {17, 4, 23, 8, 2};
    for (int i = 0; i < 5; ++i)
    {
        host.span(kAtom_tag)[i] = tags[i];
        host.span(kAtom_mass)[i] = 1;
    }
    host.clear_tag_index();
    host.rebuild_tag_index(0, 5);
    host.add_bond(4, 8, 0);
    host.add_bond(8, 2, 1);
    atv_test::dynamics::StreamDeviceInput input(host);
    auto& ctx = input.context;
    ATV::cuda::md::FixSettle water(.1);
    water.add_water(23, 17, 2);
    water.build({ctx, input.frame});
    Rattle bonds(.1);
    bonds.constrain_bond(0, 1);
    bonds.build({ctx, input.frame});
    EXPECT_TRUE(water.independent_projection(bonds));
    EXPECT_TRUE(bonds.independent_projection(water));

    // The second bond shares the last hydrogen only once the new rule
    // has been resolved into the device table.
    const auto epoch = bonds.graph_epoch();
    bonds.constrain_bond(1, 1);
    EXPECT_TRUE(water.independent_projection(bonds));
    bonds.build({ctx, input.frame});
    EXPECT_NE(epoch, bonds.graph_epoch());
    EXPECT_FALSE(water.independent_projection(bonds));
    EXPECT_FALSE(bonds.independent_projection(water));
    bonds.destroy({ctx, input.frame});
    water.destroy({ctx, input.frame});
}
#endif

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

TEST(FixRattle, LaunchKeepsThreeArmProjectionOnOriginalPeriodicImage)
{
    // A coupled Newton step can overshoot x = Lx/2 and converge to the
    // negative image of the third arm, even with zero distance residual.
    // Its first linearized update takes dx from 0.5 to 1.25 A. The
    // sequential sweep shortens the opposite arm first, keeping dx
    // below 1.2 A. All coordinates are exact in the primary column.
    for (bool tilted : {false, true})
    {
        SCOPED_TRACE(tilted);
        for (bool setup : {true, false})
        {
            SCOPED_TRACE(setup);
            cpu::Frame host(4);
            const double tilt = tilted ? .5 : 0.;
            auto h = Mat3::diagonal(2.4, 10, 10);
            h(0, 1) = tilt;
            host.box = cpu::Box(h);
            for (int i = 0; i < 4; ++i)
            {
                host.span(kAtom_tag)[i] = i + 1;
                host.span(kAtom_mass)[i] = 1;
            }
            host.span(kAtom_x)[1] = setup ? -.75 : -.5;
            host.span(kAtom_y)[2] = 1;
            host.span(kAtom_x)[3] = setup ? .5 : 1;
            host.clear_tag_index();
            host.rebuild_tag_index(0, 4);
            host.add_bond(1, 2, 0);
            host.add_bond(1, 3, 1);
            host.add_bond(1, 4, 1);
            atv_test::dynamics::StreamDeviceInput input(host);
            const ATV::cuda::geom_t cell[9] = {2.4, tilt, 0, 0, 10, 0, 0, 0, 10};
            input.context.host_box.assign_cell(cell);
            input.context.md.setup_only = setup;
            Rattle fix(1);
            fix.constrain_bond(0, .5);
            fix.constrain_bond(1, 1);
            fix.build({input.context, input.frame});
            const ATV::cuda::pos_t drift[] = {0, -.75, 0, .5};
            if (!setup)
            {
                fix.launch({input.context, input.frame, slot_of(md::Phase::initial_integrate), 0});
                ATV_CUDA_CHECK(
                    cudaMemcpyAsync(input.frame.atoms.x, drift, sizeof(drift), cudaMemcpyHostToDevice, input.stream));
                fix.launch({input.context, input.frame, slot_of(md::Phase::post_integrate), 0});
            }
            ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
            fix.destroy({input.context, input.frame});
            ATV::cuda::to_cpu(input.frame, host);
            const double dx = host.span(kAtom_x)[3] - host.span(kAtom_x)[0];
            const double dy = host.span(kAtom_y)[3] - host.span(kAtom_y)[0];
            EXPECT_GT(dx, 0);
            EXPECT_LT(dx, 1.2);
            EXPECT_NEAR(dx * dx + dy * dy, 1, Rattle::default_tolerance());
            const double dv = host.span(kAtom_vx)[3] - host.span(kAtom_vx)[0];
            EXPECT_NEAR(dv, setup ? 0 : dx - .5, Rattle::default_tolerance());
        }
    }
}

TEST(FixRattle, LaunchSolvesStarsOfEverySizeAndWatersToTheTolerance)
{
    // 35 stars with one, two and three arms and 35 waters in a triclinic
    // cell, many across its faces. 35 leaves a last warp partly empty.
    constexpr int copies = 35;
    constexpr int sites = 2 + 3 + 4 + 3;
    constexpr double oh = .9572, hh = 1.5139, ch = 1.09, nh = 1.01;
    constexpr double center_mass[] = {12.011, 14.007, 12.011, 15.9994};
    constexpr double leaf[3][3] = {{ch, 0, 0}, {-.35, 1.03, 0}, {-.35, -.5, .9}};
    cpu::Frame host(copies * sites);
    auto h = Mat3::diagonal(24, 22, 20);
    h(0, 1) = -8;
    h(0, 2) = 7;
    h(1, 2) = -9;
    host.box = cpu::Box(h);
    struct Pair
    {
        int i, j;
        double d;
    };
    std::vector<Pair> pairs;
    std::vector<int> oxygens;
    int n = 0;
    for (int c = 0; c < copies; ++c)
    {
        for (int kind = 0; kind < 4; ++kind)
        {
            const int arms = kind < 3 ? kind + 1 : 2;
            const int center = n;
            for (int k = 0; k <= arms; ++k, ++n)
            {
                double r[3] = {7.3 * c + 3.1 * kind, 5.9 * c, 3.7 * c - 2.3 * kind};
                for (int d = 0; d < 3 && k > 0; ++d)
                    r[d] += leaf[k - 1][d] * (kind == 3 ? oh / ch : 1);
                // Ideal geometry of water; stars only need a start nearby.
                if (kind == 3 && k > 0)
                {
                    const double half = hh / 2;
                    r[0] = 7.3 * c + 3.1 * kind + (k == 1 ? half : -half);
                    r[1] = 5.9 * c + std::sqrt(oh * oh - half * half);
                    r[2] = 3.7 * c - 2.3 * kind;
                }
                double s[3];
                s[2] = std::floor(r[2] / 20);
                s[1] = std::floor((r[1] + 9 * r[2] / 20) / 22);
                s[0] = std::floor((r[0] + 8 * (r[1] + 9 * r[2] / 20) / 22 - 7 * r[2] / 20) / 24);
                host.span(kAtom_x)[n] = r[0] - 24 * s[0] + 8 * s[1] - 7 * s[2];
                host.span(kAtom_y)[n] = r[1] - 22 * s[1] + 9 * s[2];
                host.span(kAtom_z)[n] = r[2] - 20 * s[2];
                host.span(kAtom_tag)[n] = n + 1;
                host.span(kAtom_mass)[n] = k == 0 ? center_mass[kind] : (kind == 3 ? 1.008 : 3.024);
            }
            for (int k = 1; k <= arms; ++k)
                pairs.push_back({center, center + k, kind == 3 ? oh : (kind == 1 ? nh : ch)});
            if (kind == 3)
            {
                pairs.push_back({center + 1, center + 2, hh});
                oxygens.push_back(center);
            }
        }
    }
    host.clear_tag_index();
    host.rebuild_tag_index(0, n);
    for (const auto& p : pairs)
    {
        // Alternate the order of center and leaf.
        if (p.d != oh && p.d != hh)
            host.add_bond((p.j % 2 ? p.i : p.j) + 1, (p.j % 2 ? p.j : p.i) + 1, p.d == ch ? 0 : 1);
    }
    atv_test::dynamics::StreamDeviceInput input(host);
    ATV::cuda::geom_t cell[9];
    for (int k = 0; k < 9; ++k)
        cell[k] = h(k / 3, k % 3);
    input.context.host_box.assign_cell(cell);
    constexpr double dt = .1;
    Rattle stars(dt);
    stars.constrain_bond(0, ch);
    stars.constrain_bond(1, nh);
    ATV::cuda::md::FixSettle waters(dt);
    for (const int o : oxygens)
        waters.add_water(o + 1, o + 2, o + 3);
    stars.build({input.context, input.frame});
    waters.build({input.context, input.frame});
    auto both = [&](md::Phase phase) {
        stars.launch({input.context, input.frame, slot_of(phase), 0});
        waters.launch({input.context, input.frame, slot_of(phase), 0});
    };
    auto disturb = [&](auto* column, double amplitude, int seed) {
        std::vector<std::remove_pointer_t<decltype(column)>> values(n);
        ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
        ATV_CUDA_CHECK(cudaMemcpy(values.data(), column, n * sizeof(values[0]), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i)
            values[i] += amplitude * std::sin(1.7 * i + seed);
        ATV_CUDA_CHECK(cudaMemcpy(column, values.data(), n * sizeof(values[0]), cudaMemcpyHostToDevice));
    };
    const auto& a = input.frame.atoms;
    both(md::Phase::initial_integrate);
    disturb(a.x, .05, 1);
    disturb(a.y, .05, 2);
    disturb(a.z, .05, 3);
    both(md::Phase::post_integrate);
    disturb(a.vx, .5, 4);
    disturb(a.vy, .5, 5);
    disturb(a.vz, .5, 6);
    both(md::Phase::final_integrate);
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    stars.destroy({input.context, input.frame});
    waters.destroy({input.context, input.frame});
    ATV::cuda::to_cpu(input.frame, host);

    // Stored coordinates resolve 2^-48 of the cell in mixed and FP64 builds.
    const double rounding = sizeof(ATV::cuda::mixed_t) == 8 ? 24 * 0x1p-46 : 24 * 0x1p-22;
    for (const auto& p : pairs)
    {
        double r[3], v[3];
        int d = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            r[d++] = host.span(key)[p.i] - host.span(key)[p.j];
        d = 0;
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
            v[d++] = host.span(key)[p.i] - host.span(key)[p.j];
        host.box.min_image(r[0], r[1], r[2]);
        const double tolerance = Rattle::default_tolerance() * p.d * p.d;
        EXPECT_NEAR(r[0] * r[0] + r[1] * r[1] + r[2] * r[2], p.d * p.d, tolerance + 2 * p.d * rounding) << p.i;
        EXPECT_NEAR(r[0] * v[0] + r[1] * v[1] + r[2] * v[2], 0, tolerance + 2 * p.d * rounding) << p.i;
    }
}

TEST(FixRattle, BuildProjectsDistortedCollinearStarsAcrossPeriodicFace)
{
    // The first center has three unequal partners. Unwrap the left leaf by
    // -10 A. Conservation of the center of mass fixes the translation and
    // all longitudinal velocities must become the center-of-mass velocity.
    // The second star has an almost massless center. Its Jacobian is nearly
    // rank one, but correcting the center alone suffices to tolerance.
    cpu::Frame host(8);
    host.box = cpu::Box::cubic(10);
    constexpr double x[] = {9.1, .25, 1.6, 2.15, 4.125, 3, 5, 6};
    constexpr double mass[] = {1, 3, 2, 4, 1e-14, 1, 1, 1};
    for (int i = 0; i < 8; ++i)
    {
        host.span(kAtom_tag)[i] = i + 1;
        host.span(kAtom_mass)[i] = mass[i];
        host.span(kAtom_x)[i] = x[i];
        host.span(kAtom_vx)[i] = i == 3 ? 1 : 0;
    }
    host.clear_tag_index();
    host.rebuild_tag_index(0, 8);
    host.add_bond(1, 2, 0);
    host.add_bond(2, 3, 0);
    host.add_bond(4, 2, 1);
    host.add_bond(5, 6, 0);
    host.add_bond(5, 7, 0);
    host.add_bond(5, 8, 1);
    atv_test::dynamics::StreamDeviceInput input(host);
    const ATV::cuda::geom_t cell[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    input.context.host_box.assign_cell(cell);
    input.context.md.setup_only = true;
    Rattle fix(.1);
    fix.constrain_bond(0, 1);
    fix.constrain_bond(1, 2);
    fix.build({input.context, input.frame});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    fix.destroy({input.context, input.frame});
    ATV::cuda::to_cpu(input.frame, host);
    constexpr double expected[] = {9.265, .265, 1.265, 2.265, 4, 3, 5, 6};
    for (int i = 0; i < 8; ++i)
    {
        EXPECT_NEAR(host.span(kAtom_x)[i], expected[i], 2 * Rattle::default_tolerance()) << i;
        EXPECT_NEAR(host.span(kAtom_vx)[i], i < 4 ? .4 : 0., 2 * Rattle::default_tolerance()) << i;
    }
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
