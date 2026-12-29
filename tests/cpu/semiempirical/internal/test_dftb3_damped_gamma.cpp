#include "atomiverse/cpu/semiempirical/internal/dftb3_damped_gamma.h"
#include <gtest/gtest.h>

using namespace ATV::cpu::semiempirical::internal;

TEST(DampedGamma, ConstructorMatchesDirectedAndMixedDerivatives)
{
    constexpr double r = 2.3;
    constexpr double h = 1e-4;
    for (bool damp : {false, true})
    {
        for (double a : {0.4195, 0.4954})
        {
            const double b = 0.4954;
            auto coefficients = [&](double first) -> std::optional<HydrogenDamping> {
                if (damp)
                    return HydrogenDamping((first + b) / 2, 4.);
                return std::nullopt;
            };
            const auto damping = coefficients(a);
            const DampedGamma g(r, a, b, damping);
            const DampedGamma plus(r + h, a, b, damping);
            const DampedGamma minus(r - h, a, b, damping);
            EXPECT_NEAR(g.radial, (plus.value - minus.value) / (2 * h), 1e-8);
            EXPECT_NEAR(g.ur, (plus.u - minus.u) / (2 * h), 1e-8);
            if (a != b)
            {
                EXPECT_NEAR(g.u,
                            (DampedGamma(r, a + h, b, coefficients(a + h)).value -
                             DampedGamma(r, a - h, b, coefficients(a - h)).value) /
                                (2 * h),
                            1e-7);
            }
            else if (!damp)
            {
                EXPECT_NEAR(g.u,
                            (dftb_gamma::gamma_au(r, a + h, b + h) - dftb_gamma::gamma_au(r, a - h, b - h)) / (2 * h),
                            1e-7);
            }
            if (damp)
            {
                EXPECT_GT(g.value, dftb_gamma::gamma_au(r, a, b));
            }
            else
            {
                EXPECT_DOUBLE_EQ(g.value, dftb_gamma::gamma_au(r, a, b));
            }
        }
    }
}

TEST(DampedGamma, ConstructorScreensOnlyHydrogenPairsAtFractionalExponent)
{
    // Elstner (1998) Slater integral at R=2 Bohr, independently integrated in Fourier space:
    // gamma = (2/pi) integral sinc(pR) f_A f_B dp, f = [1+(p/(3.2 U))^2]^-2.
    // Differentiate under the integral (both f at equal U), then apply the Gaus (2011)
    // product rule to (gamma - 1/R) exp(-mean(U)^3.5 R^2), with dmean/dU_A=1/2.
    constexpr double h = .4195;
    constexpr double o = .4954;
    auto check = [](int za, int zb, double a, double b, std::optional<double> exponent, double value, double radial,
                    double u, double ur) {
        const GammaScreening pair(za, zb, a, b, exponent);
        const DampedGamma g(2., a, b, pair.damping);
        EXPECT_NEAR(g.value, value, 1e-12);
        EXPECT_NEAR(g.radial, radial, 1e-12);
        EXPECT_NEAR(g.u, u, 1e-12);
        EXPECT_NEAR(g.ur, ur, 1e-12);
    };
    check(1, 8, h, o, 3.5, .392214040247693, -.082784359403656, .338248253937458, -.262413966775679);
    check(8, 1, o, h, 3.5, .392214040247693, -.082784359403656, .255594370193879, -.194888573466976);
    check(1, 1, h, h, 3.5, .370366010114456, -.067499162303322, .546291463293455, -.374172236540734);
    check(8, 8, o, o, 3.5, .379756609576531, -.082604257279401, .433080530919918, -.317404143678189);
    check(1, 8, h, o, std::nullopt, .360351953269428, -.069520309231247, .299882101966163, -.186038102346951);
}
