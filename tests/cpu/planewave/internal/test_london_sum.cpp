#include "atomiverse/cpu/planewave/internal/london_sum.h"
#include <gtest/gtest.h>

using ATV::Mat3;
using ATV::Vec3;
using ATV::cpu::pw::internal::LondonSum;
using ATV::electronic::LondonD2;

TEST(LondonSum, ConstructorIncludesCutoffAndDampingDerivative) {
    const std::array positions{Vec3{0, 0, 0}, Vec3{3, 4, 0}};
    const std::array<std::size_t, 2> species{1, 0};
    const LondonD2 model(1, 5, {{2, 2}, {8, 3}});
    const LondonSum sum(model, Mat3::identity() * 20, positions, species);
    const double gradient = -4.0 / std::pow(5., 8);
    EXPECT_NEAR(sum.energy_ha, -1.0 / 15625, 1e-17);
    EXPECT_NEAR(sum.forces_au[0][0], 3 * gradient, 1e-17);
    EXPECT_NEAR(sum.forces_au[1][1], -4 * gradient, 1e-17);
    EXPECT_NEAR(sum.virial_ha[3], -12 * gradient, 1e-17);
}

TEST(LondonSum, ConstructorCountsObliqueSelfImagesOnceWithoutForce) {
    Mat3 cell = Mat3::identity() * 10;
    cell(0, 1) = 30;
    cell(1, 1) = 4;
    const std::array positions{Vec3{0, 0, 0}, Vec3{1, 0, 0}};
    const std::array<std::size_t, 2> species{1, 0};
    const LondonD2 model(1, 4.1, {{0, 2}, {2, 0.5}});
    const LondonSum sum(model, cell, positions, species);
    EXPECT_DOUBLE_EQ(sum.energy_ha, -1.0 / 4096);
    EXPECT_DOUBLE_EQ(sum.virial_ha[1], 6 * sum.energy_ha);
    EXPECT_DOUBLE_EQ(sum.virial_ha[0], 0);
    for (const auto& force : sum.forces_au)
        EXPECT_EQ(force, (std::array<double, 3>{}));
}

TEST(LondonSum, ConstructorRespectsWrappingAndScaleForMultipleShells) {
    Mat3 cell = Mat3::identity() * 6;
    cell(0, 2) = 2;
    std::array positions{Vec3{1, 2, 3}, Vec3{4, 3, 5}};
    const std::array<std::size_t, 2> species{0, 0};
    const LondonSum full(LondonD2(1, 13.3, {{8, 2}}), cell, positions, species);
    positions[1] = positions[1] + cell * Vec3{3, -2, 5};
    const LondonSum half(LondonD2(0.5, 13.3, {{8, 2}}), cell, positions, species);
    EXPECT_NEAR(full.energy_ha, 2 * half.energy_ha, 1e-14);
    for (int axis = 0; axis < 3; ++axis)
        EXPECT_NEAR(full.forces_au[0][axis], 2 * half.forces_au[0][axis], 1e-14);
    for (int lane = 0; lane < 6; ++lane)
        EXPECT_NEAR(full.virial_ha[lane], 2 * half.virial_ha[lane], 1e-14);
}
