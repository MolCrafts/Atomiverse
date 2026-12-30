/// @file tests/core/test_gear_pc.cpp
/// @brief Unit tests of the free functions of core/gear_pc.h: the
///        sixth-value Nordsieck predictor `md::gear_predict` and the
///        first-order Gear corrector `md::gear_correct`.

#include <cmath>

#include <gtest/gtest.h>

#include "atomiverse/core/gear_pc.h"

using namespace ATV;

namespace
{

/// x'' = −ω² x as the first-order system (x, v), integrated with the core
/// law from the exact Nordsieck vectors of x(t) = cos t (ω = 1). Returns the
/// position error at t_end.
double oscillator_error(double h, double t_end)
{
    const int steps = static_cast<int>(std::lround(t_end / h));
    // d^k cos t / dt^k at 0: 1, 0, −1, 0, 1, 0, −1.
    const double deriv[7] = {1, 0, -1, 0, 1, 0, -1};
    double zx[6];
    double zv[6];
    double scale = 1.0;
    for (int k = 0; k < 6; ++k)
    {
        zx[k] = scale * deriv[k];
        zv[k] = scale * deriv[k + 1];
        scale *= h / (k + 1);
    }
    for (int s = 0; s < steps; ++s)
    {
        md::gear_predict(zx);
        md::gear_predict(zv);
        const double rate_x = zv[0];
        const double rate_v = -zx[0];
        md::gear_correct(zx, h * rate_x);
        md::gear_correct(zv, h * rate_v);
    }
    return std::fabs(zx[0] - std::cos(steps * h));
}

} // namespace

TEST(GearPc, GearCorrectGlobalErrorFallsAsSixthPowerOfStep)
{
    const double coarse = oscillator_error(0.05, 10.0);
    const double fine = oscillator_error(0.025, 10.0);
    // Sixth order: halving h divides the error by 2⁶ = 64 (56 measured at
    // these steps, error 3.8e-10). A 2 % error in c0 or c2 lowers the
    // observed order and more than doubles the error.
    EXPECT_GT(std::log2(coarse / fine), 5.5) << "coarse " << coarse << " fine " << fine;
    EXPECT_LT(fine, 5e-10);
}

TEST(GearPc, GearCorrectForgetsDerivativeHistoryAfterFiveSteps)
{
    // The step matrix (I − c e₁ᵀ)P has eigenvalues 1, 0, 0, 0, 0, 0 with the
    // zeros nilpotent: for ẏ = 0 any start-up history is gone after five
    // steps, exactly. Any wrong c1..c5 leaves a non-zero eigenvalue.
    double z[6] = {1.0, 0.3, -0.2, 0.5, 0.1, -0.4};
    for (int step = 0; step < 5; ++step)
    {
        md::gear_predict(z);
        md::gear_correct(z, 0.0);
    }
    for (int k = 1; k < 6; ++k)
        EXPECT_NEAR(z[k], 0.0, 1e-14) << "z" << k;
}

TEST(GearPc, GearCorrectIntegratesQuinticRateAtStartup)
{
    // f(t) = t(t+1)...(t+4) vanishes on the five history nodes.
    // Over [0,1] integrate t^5 + 10t^4 + 35t^3 + 50t^2 + 24t.
    double z[6]{};
    md::gear_correct(z, 120.0);
    EXPECT_NEAR(z[0], 1. / 6 + 2 + 35. / 4 + 50. / 3 + 12, 1e-14);
}
