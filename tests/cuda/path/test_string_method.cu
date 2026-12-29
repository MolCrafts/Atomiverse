#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/path/string_method.h"
#include "atomiverse/cuda/driver/criterion.cuh"
#include "atomiverse/cuda/path/string_method.cuh"
#include <array>
#include <gtest/gtest.h>

#include "../../support/device_surfaces.cuh"
using namespace ATV;

// Coordinates and forces pass through the columns of the device Frame.
constexpr double kTol = ATV::cuda::kPrecisionMode == ATV::cuda::PrecisionMode::Double ? 1e-9 : 1e-6;

TEST(StringMethod, RunMatchesCpuAcrossTilesAndPartialChunks)
{
    constexpr int n = 513;
    cpu::Frame a(n);
    cpu::Frame b(n);
    a.box = b.box = cpu::Box::cubic(20);
    for (int j = 0; j < n; ++j)
    {
        a.span(kAtom_x)[j] = -0.9 + j * 0.0001;
        b.span(kAtom_x)[j] = 0.8 + j * 0.0002;
        a.span(kAtom_y)[j] = 0.25;
        b.span(kAtom_y)[j] = 0.375;
        a.span(kAtom_z)[j] = b.span(kAtom_z)[j] = -0.5;
    }
    cpu::path::StringMethod ref(7, 0.002, 35, 0);
    ATV::cuda::path::StringMethod device(7, 0.002, 35, 0);
    ref.set_evaluator(atv_test::double_well_surface());
    device.set_evaluator(atv_test::DeviceDoubleWell{});
    ASSERT_EQ(device.run(a, b), ref.run(a, b));
    EXPECT_FALSE(device.converged());
    for (int i = 0; i < 7; ++i)
    {
        cpu::Frame x;
        cpu::Frame y;
        ref.image(i, x);
        device.image(i, y);
        EXPECT_NEAR(device.energy(i), ref.energy(i), kTol * std::abs(ref.energy(i)));
        const auto compare = [&](const auto& keys) {
            for (auto key : keys)
            {
                auto u = x.span(key);
                auto v = y.span(key);
                for (int j = 0; j < n; ++j)
                    ASSERT_NEAR(u[j], v[j], kTol);
            }
        };
        compare(std::array{kAtom_x, kAtom_y, kAtom_z});
        compare(std::array{kAtom_fx, kAtom_fy, kAtom_fz});
        if (i && i < 6)
        {
            auto p = ref.projected_force(i);
            auto q = device.projected_force(i);
            for (int j = 0; j < 3 * n; ++j)
                ASSERT_NEAR(p[j], q[j], kTol);
        }
    }
}
TEST(StringMethod, RunStopsAfterFirstCollapsedUpdate)
{
    cpu::Frame a(1);
    a.box = cpu::Box::cubic(20);
    a.span(kAtom_x)[0] = 1;
    a.span(kAtom_y)[0] = 0.5;
    a.span(kAtom_z)[0] = 0;
    ATV::cuda::path::StringMethod device(5, 0.125, 100, 1);
    device.set_evaluator(atv_test::DeviceDoubleWell{});
    ASSERT_EQ(device.run(a, a), 1);
    EXPECT_TRUE(device.converged());
    EXPECT_NEAR(device.projected_force(2)[1], -0.5, kTol);
    EXPECT_NEAR(device.energy(2), 0.5 * 0.4375 * 0.4375, kTol);
    a.span(kAtom_y)[0] = 0.25;
    ASSERT_EQ(device.run(a, a), 1);
    EXPECT_TRUE(device.converged());
    EXPECT_NEAR(device.projected_force(2)[1], -0.25, kTol);
    device.set_convergence(0);
    device.set_max_iter(2);
    EXPECT_EQ(device.run(a, a), 2);
    EXPECT_FALSE(device.converged());
}

TEST(StringMethod, ProjectedForceRetainsSmallTangentContribution)
{
    // All y chords are one. Opposing large forces in different tiles leave a
    // dot product of -2^-34, divided by 1024 in the projection.
    cpu::Frame a(1024);
    cpu::Frame b(1024);
    a.box = b.box = cpu::Box::cubic(4e6);
    a.span(kAtom_y)[0] = 0x1p20;
    a.span(kAtom_y)[256] = 0x1p-34;
    a.span(kAtom_y)[512] = -0x1p20;
    for (int j = 0; j < 1024; ++j)
    {
        b.span(kAtom_y)[j] = a.span(kAtom_y)[j] + .5;
        a.span(kAtom_y)[j] -= .5;
    }
    ATV::cuda::path::StringMethod device(3, .01, 1);
    device.set_evaluator(atv_test::DeviceDoubleWell{});
    device.run(a, b);
    // The mixed build rounds a force to 2^-42.
    EXPECT_NEAR(device.projected_force(1)[3 * 1023 + 1], 0x1p-44, 0x1p-51);
}

TEST(StringMethod, RunRejectsMissingEvaluatorAndSecondCriterion)
{
    cpu::Frame a(1);
    a.box = cpu::Box::cubic(20);
    ATV::cuda::path::StringMethod bare(3);
    ATV::cuda::path::StringMethod judged(3);
    EXPECT_THROW(bare.run(a, a), std::runtime_error);
    judged.set_evaluator(atv_test::DeviceDoubleWell{});
    judged.add_criterion(ATV::cuda::ForceConverged{.01});
    EXPECT_THROW(judged.run(a, a), std::invalid_argument);
}
