#include "atomiverse/core/ewald_2d.h"
#include <gtest/gtest.h>

using namespace ATV::longrange;

TEST(PlanarMode, StrainFactorDifferentiatesGaussianOverSquare) {
    // -2 d log(exp(-s/4)/s)/ds at s=4.
    EXPECT_DOUBLE_EQ(PlanarMode::strain_factor(.25, .25), 1);
}

TEST(SlabQuadrature, ConstructorIntegratesNeutralZeroMode) {
    // Two charges +/-1 at separation d, subtract the diagonal constant.
    constexpr double a = 1.25, d = 3;
    const SlabQuadrature grid(12, 10, d, a, 1e-17);
    double integral = 0;
    for (auto [t, w] : grid.nodes) {
        const double s = 2 * std::sin(t * d / 2) / t;
        integral += w * s * s;
    }
    const double pi = ATV::units::pi;
    EXPECT_NEAR(integral,
                2 * pi / 120
                    * (d * std::erf(a * d)
                       + std::expm1(-a * a * d * d) / (a * std::sqrt(pi))),
                1e-14);
}
