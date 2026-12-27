/// @file tests/core/test_dynamics_math.cpp
/// @brief Unit tests of the free functions of core/dynamics_math.h:
///        `md::isotropic_pressure`, `md::berendsen_dilation`,
///        `md::ramp_target` and `md::nhc_half_step`.

#include <cmath>

#include <gtest/gtest.h>

#include "atomiverse/core/dynamics_math.h"

using namespace ATV;

TEST(DynamicsMath, NhDriftPreservesTranslationOnFixedAxis) {
    // The rounded product alone would cancel x exactly.
    const double v = -std::nextafter(1., 0.);
    const double dt = std::nextafter(1., 2.);
    EXPECT_EQ(md::internal::nh_drift(1., v, 0., dt), -0x1p-53 + 0x1p-105);
}

TEST(DynamicsMath, NhDriftCombinesSubUlpRemapAndTranslation) {
    // The half-dilation rounds to one and the translation alone ties down.
    EXPECT_EQ(md::internal::nh_drift(1., 0x1p-53, std::expm1(0x1p-54), 1.),
              std::nextafter(1., 2.));
}

TEST(DynamicsMath, ShakePredictRetainsSubUlpDisplacements) {
    // Both terms are below half a spacing at x, but together round up.
    constexpr double x = 16.0;
    EXPECT_EQ(md::internal::shake_predict(x, 0x1p-50, 0x1p-50, 1.0, 1.5),
              std::nextafter(x, 17.0));
}

TEST(DynamicsMath, ShakeUpdateRetainsRadialIncrementAtLargeOrigin) {
    // Two equal masses share the excess length equally. Forming the
    // separation at the box origin loses part of the radial increment.
    const double ref[] = {1, 0, 0}, u[] = {1.e-5, 0, 0};
    double xi[] = {24 + u[0], 0, 0}, xj[] = {23, 0, 0};
    const double r[] = {xi[0] - xj[0], 0, 0};
    double lambda = 0;
    const double error = md::internal::shake_update(
        xi, xj, r, ref, 1., 1., 1., 1.e-10, true, lambda, u, 72.);
    EXPECT_GT(error, 1.e-10);
    EXPECT_NEAR(lambda, -u[0] / 2, 2.e-20);
    EXPECT_NEAR(xi[0] - xj[0], 1, 4.e-15);
}

TEST(DynamicsMath,
     IsotropicPressureIncludesKineticAndVolumeWithCompressiveSign) {
    const double virial[6]{6, 12, 18};
    const double kinetic[6]{3, 6, 9};
    EXPECT_DOUBLE_EQ(md::isotropic_pressure(virial, kinetic, 6.0), 3.0);
    EXPECT_DOUBLE_EQ(md::isotropic_pressure(virial, kinetic, 12.0), 1.5);
}

TEST(DynamicsMath, BerendsenDilationUsesBulkModulusAndBoundsVolumeChange) {
    EXPECT_NEAR(md::berendsen_dilation(3.0, 1.0, 1.0, 10.0, 2.0),
                std::cbrt(1.1), 1e-14);
    EXPECT_NEAR(md::berendsen_dilation(1e9, 0.0, 1.0, 1.0, 1.0), std::cbrt(2.0),
                1e-14);
    EXPECT_NEAR(md::berendsen_dilation(0.0, 1e9, 1.0, 1.0, 1.0), std::cbrt(0.5),
                1e-14);
}

TEST(DynamicsMath, RampTargetUsesFullWidthClockAndClampsAtEndpoints) {
    const BigInt first = BigInt(1) << 60;
    EXPECT_DOUBLE_EQ(
        md::ramp_target(100.0, 300.0, first + 5, first, first + 10), 200.0);
    EXPECT_DOUBLE_EQ(
        md::ramp_target(100.0, 300.0, first - 1, first, first + 10), 100.0);
    EXPECT_DOUBLE_EQ(
        md::ramp_target(100.0, 300.0, first + 11, first, first + 10), 300.0);
}

TEST(DynamicsMath, NhcHalfStepSingleLinkMatchesSymmetricThermostatEquations) {
    double position = 0.2, velocity = 0.3, mass = 2, ke = 4;
    constexpr double h = 0.1, target = 3;
    const double middle = velocity + (2 * ke - target) / mass * (h / 2);
    const double scale = std::exp(-middle * h);
    const double final_ke = ke * scale * scale;
    const double final_velocity =
        middle + (2 * final_ke - target) / mass * (h / 2);
    EXPECT_DOUBLE_EQ(
        md::nhc_half_step(&position, &velocity, &mass, 1, ke, target, 1, h, 1),
        scale);
    EXPECT_DOUBLE_EQ(position, 0.2 + middle * h);
    EXPECT_DOUBLE_EQ(ke, final_ke);
    EXPECT_DOUBLE_EQ(velocity, final_velocity);
}

TEST(DynamicsMath, NhcHalfStepPropagatesStoredAccelerationAcrossThreeLinks) {
    // The physical reservoir is at target, so link zero stays stationary.
    // The outer link's incoming acceleration sets both exponential factors
    // on the middle link before the return sweep refreshes the accelerations.
    double x[3]{}, v[3]{}, a[]{0., -1., -0.5};
    const double mass[]{3., 1., 1.};
    double kinetic = 1.5;
    constexpr double h = 0.2, kick = h / 2;
    const double outer = -0.5 * kick;
    const double factor = std::exp(-outer * h / 4);
    const double middle = -kick * factor;
    const double final_middle = (middle * factor - kick) * factor;
    EXPECT_DOUBLE_EQ(md::nhc_half_step(x, v, mass, 3, kinetic, 3, 1, h, 1, a),
                     1.);
    EXPECT_DOUBLE_EQ(x[1], h * middle);
    EXPECT_DOUBLE_EQ(x[2], h * outer);
    EXPECT_DOUBLE_EQ(v[1], final_middle);
    EXPECT_DOUBLE_EQ(a[2], final_middle * final_middle - 1.);
    EXPECT_DOUBLE_EQ(v[2], outer + kick * a[2]);
}
