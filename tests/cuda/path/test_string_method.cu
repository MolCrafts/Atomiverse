#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/path/string_method.cuh"
#include <gtest/gtest.h>
using namespace ATV;

TEST(StringMethod, RunMatchesCpuAcrossTilesAndPartialChunks) {
    constexpr int n = 513;
    cpu::Frame a(n), b(n);
    for (int j = 0; j < n; ++j) {
        a.span(kAtom_x)[j] = -0.9 + j * 0.0001;
        b.span(kAtom_x)[j] = 0.8 + j * 0.0002;
        a.span(kAtom_y)[j] = 0.25;
        b.span(kAtom_y)[j] = 0.375;
        a.span(kAtom_z)[j] = b.span(kAtom_z)[j] = -0.5;
    }
    cpu::path::StringMethod ref(7, 0.002, 35, 0);
    ATV::cuda::path::StringMethod device(7, 0.002, 35, 0);
    ref.use_double_well();
    device.use_double_well();
    ASSERT_EQ(device.run(a, b), ref.run(a, b));
    EXPECT_FALSE(device.converged());
    for (int i = 0; i < 7; ++i) {
        cpu::Frame x, y;
        ref.image(i, x);
        device.image(i, y);
        EXPECT_NEAR(device.energy(i), ref.energy(i),
                    1e-9 * std::abs(ref.energy(i)));
        for (auto key :
             {kAtom_x, kAtom_y, kAtom_z, kAtom_fx, kAtom_fy, kAtom_fz}) {
            auto u = x.span(key), v = y.span(key);
            for (int j = 0; j < n; ++j)
                ASSERT_NEAR(u[j], v[j], 1e-9 * std::abs(u[j]));
        }
        if (i && i < 6) {
            auto p = ref.projected_force(i), q = device.projected_force(i);
            for (int j = 0; j < 3 * n; ++j)
                ASSERT_NEAR(p[j], q[j], 1e-9 * std::abs(p[j]));
        }
    }
}
TEST(StringMethod, RunStopsAfterFirstCollapsedUpdate) {
    cpu::Frame a(1);
    a.span(kAtom_x)[0] = 1;
    a.span(kAtom_y)[0] = 0.5;
    a.span(kAtom_z)[0] = 0;
    ATV::cuda::path::StringMethod device(5, 0.125, 100, 1);
    device.use_double_well();
    ASSERT_EQ(device.run(a, a), 1);
    EXPECT_TRUE(device.converged());
    EXPECT_EQ(device.projected_force(2)[1], -0.5);
    EXPECT_EQ(device.energy(2), 0.5 * 0.4375 * 0.4375);
    a.span(kAtom_y)[0] = 0.25;
    ASSERT_EQ(device.run(a, a), 1);
    EXPECT_TRUE(device.converged());
    EXPECT_EQ(device.projected_force(2)[1], -0.25);
    device.f_tol = 0;
    device.max_iter = 2;
    EXPECT_EQ(device.run(a, a), 2);
    EXPECT_FALSE(device.converged());
}
