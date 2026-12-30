#include "../../../src/cpu/semiempirical/stda_xtb_internal.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include <gtest/gtest.h>
#include <numbers>
#include <numeric>

namespace ATV::cpu::semiempirical::internal::stda
{
TEST(StdaXtbOrbitals, ConstructorResolvesDiffuseAceneBasis)
{
    // Fifteen fused regular rings (1.40 A), terminated by 1.09 A C-H bonds.
    // Check the orbital solve alone, before building the response matrix.
    Frame frame(96);
    int atom = 0;
    const double dx = std::numbers::sqrt3 * .7;
    auto pair = [&](int z, double x, double y) {
        for (int sign : {-1, 1})
        {
            frame.span(kAtom_atomic_number)[atom] = z;
            frame.span(kAtom_x)[atom] = x;
            frame.span(kAtom_y)[atom] = sign * y;
            frame.span(kAtom_z)[atom] = 0;
            ++atom;
        }
    };
    for (int i = 0; i <= 30; ++i)
        pair(6, i * dx, (1 + i % 2) * .7);
    for (int i = 1; i < 30; i += 2)
        pair(1, i * dx, 2.49);
    pair(1, -std::numbers::sqrt3 * .545, 1.245);
    pair(1, 30 * dx + std::numbers::sqrt3 * .545, 1.245);

    const Orbitals ref(frame, 2.8 * 12 * units::kEvInHartree);
    EXPECT_EQ(ref.occupied, (62 * 4 + 34) / 2);
    EXPECT_GT(ref.virtual_end, ref.occupied);
    // Each retained orbital must still have unit S norm after rescaling.
    const int m = ref.offset.back();
    for (int j = 0; j < ref.virtual_end; ++j)
    {
        double norm2 = 0;
        for (int i = 0; i < m; ++i)
        {
            norm2 += ref.coefficients(i, j) *
                     std::inner_product(&ref.overlap(0, i), &ref.overlap(0, i) + m, &ref.coefficients(0, j), 0.);
        }
        EXPECT_NEAR(norm2, 1., 1e-11);
    }
}

TEST(StdaXtbOrbitals, IntegralsConcentricGaussianMoments)
{
    // exp(-r²) and x exp(-r²). Variance of exp(-2r²) is 1/4 along x.
    basis::Shell shell;
    shell.prim.push_back({1., 1.});
    const double volume = std::pow(std::numbers::pi / 2, 1.5);
    const auto sp = integrals(shell, -1, {}, shell, 0, {});
    EXPECT_EQ(sp.overlap, 0.);
    EXPECT_NEAR(sp.position[0], volume / 4, 1e-14);
    const auto pp = integrals(shell, 0, {}, shell, 0, {});
    EXPECT_NEAR(pp.overlap, volume / 4, 1e-14);
    EXPECT_NEAR(pp.kinetic, 2.5 * volume / 4, 1e-14);
}

TEST(StdaXtbOrbitals, OnsiteUsesFittedEnergyScale)
{
    // H valence at CN=1, Grimme & Bannwarth, doi:10.1063/1.4959605.
    EXPECT_NEAR(onsite(-13.751157, 1, false), -13.751157 * 1.003 / 27.21139570, 1e-14);
    EXPECT_NEAR(onsite(-14.339618, 1, true), -14.339618 * 1.027 / 27.21139570, 1e-14);
}

TEST(StdaXtbOrbitals, SubtractPopulationCountsBothSpins)
{
    // One doubly occupied MO (3/5,4/5), identity overlap and +/- .1 CM5 correction.
    const linalg::RealMatrix c = {{.6}, {.8}};
    double q[] = {1.1, .9};
    const int owners[] = {0, 1};
    subtract_population(q, owners, c, c, 1);
    EXPECT_NEAR(q[0], .38, 1e-14);
    EXPECT_NEAR(q[1], -.38, 1e-14);
}
} // namespace ATV::cpu::semiempirical::internal::stda
