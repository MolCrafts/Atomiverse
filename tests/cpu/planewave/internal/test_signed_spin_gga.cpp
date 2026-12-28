#include "atomiverse/cpu/planewave/internal/signed_spin_gga.h"
#include <gtest/gtest.h>

namespace ATV::cpu::pw::internal {
// QE 7.6 XClib values from regressions/pw/empty-spin/point.cpp.
TEST(QeSpinGga, QeSpinGgaSeparatesExteriorAndRegularizedEndpoint) {
    for (int s : {0, 1}) {
        XcPointInput input;
        input.rho[s] = .05;
        input.rho[1 - s] = -.01;
        input.gradient[1 - s][1] = .01;
        auto point = signed_spin_gga(input, electronic::kPbeParameters);
        EXPECT_NEAR(point.energy, -.013726600509598378, 1e-14);
        EXPECT_NEAR(point.potential[s], -.45276250200344215, 1e-13);
        EXPECT_NEAR(point.potential[1 - s], -.19279332738966373, 1e-13);
        EXPECT_EQ(point.flux[1 - s][1], 0);
        input.rho[s] = .04;
        input.rho[1 - s] = 0;
        point = signed_spin_gga(input, electronic::kPbeParameters);
        EXPECT_NEAR(point.energy, -.013702503528684837, 1e-14);
        EXPECT_NEAR(point.potential[s], -.45353857613770654, 1e-13);
        EXPECT_NEAR(point.potential[1 - s], -.14149084572202716, 1e-12);
        EXPECT_NEAR(point.flux[s][1], .004726303869900108, 1e-14);
        EXPECT_EQ(point.flux[1 - s][1], point.flux[s][1]);
        for (double b : {-1e-12, 1e-12}) {
            input.rho[1 - s] = b;
            input.rho[s] = .04 - b;
            EXPECT_NEAR(
                signed_spin_gga(input, electronic::kPbeParameters).flux[s][1],
                b < 0 ? 0. : point.flux[s][1], 1e-14);
        }
    }
}

TEST(QeSpinGga, QeSpinGgaMasksVacuumAndIndependentGradientThresholds) {
    XcPointInput input;
    const auto sample = [&](double n, double g) {
        input.rho[0] = n;
        input.gradient[0][0] = g;
        return signed_spin_gga(input, electronic::kPbeParameters);
    };
    EXPECT_EQ(sample(1e-10, .01).energy, 0);
    EXPECT_EQ(sample(.04, 1e-10).flux[0][0], 0);
    EXPECT_LT(sample(.04, 2e-10).flux[0][0], 0);
    EXPECT_EQ(sample(.04, 1e-6).flux[1][0], 0);
    EXPECT_GT(sample(.04, 2e-6).flux[1][0], 0);
    EXPECT_EQ(sample(1e-6, 2e-6).flux[1][0], 0);
    EXPECT_GT(sample(2e-6, 2e-6).flux[1][0], 0);
}

// In the interior both enhancement terms are active and differentiable.
TEST(QeSpinGga, QeSpinGgaMatchesEnergyVariationsInBothSpinChannels) {
    XcPointInput input{{.06, .02}, {{.008, .02, -.01}, {.014, -.005, .003}}};
    for (auto parameters :
         {electronic::kPbeParameters, electronic::kPbeSolParameters,
          electronic::kRevPbeParameters, electronic::kRpbeParameters}) {
        const auto point = signed_spin_gga(input, parameters);
        const auto derivative = [&](double& value) {
            constexpr double step = 1e-7;
            const double original = value;
            value = original + step;
            const auto plus = signed_spin_gga(input, parameters).energy;
            value = original - step;
            const auto minus = signed_spin_gga(input, parameters).energy;
            value = original;
            return (plus - minus) / (2 * step);
        };
        for (int spin = 0; spin < 2; ++spin) {
            EXPECT_NEAR(point.potential[spin], derivative(input.rho[spin]),
                        1e-9);
            for (int d = 0; d < 3; ++d)
                EXPECT_NEAR(point.flux[spin][d],
                            derivative(input.gradient[spin][d]), 1e-9);
        }
    }
}
} // namespace ATV::cpu::pw::internal
