#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/spin_orbital_integrals.h"
#include "atomiverse/cpu/scf/internal/uadc3_ip.h"
#include <gtest/gtest.h>

namespace ATV::cpu::scf::internal
{
namespace
{
using Vector = Uadc3Ip::Vector;
struct Uadc3IpFixture : testing::Test
{
    xt::xtensor<double, 2> identity = {{1., 0.}, {0., 1.}};
    xt::xtensor<double, 4> eri = xt::zeros<double>({2, 2, 2, 2});
    Vector eps = {.25, .25, 1.25, 1.25};
};

TEST_F(Uadc3IpFixture, ApplyCouplesBothDirectionsWithHolePermutationSign)
{
    // Two spatial orbitals. (01|01)=0 kills T, so B contains just
    // -<beta alpha || a i>. Exchanging the spins reverses its sign.
    eri(0, 0, 0, 0) = .5;
    eri(0, 0, 1, 1) = eri(1, 1, 0, 0) = .25;
    eri(0, 1, 0, 0) = eri(1, 0, 0, 0) = eri(0, 0, 0, 1) = eri(0, 0, 1, 0) = .125;
    const SpinOrbitalIntegrals g(eri, identity, identity, 1, 1);
    Uadc3Ip matrix(g, 2, eps);
    for (int s = 0; s < 2; ++s)
    {
        const double coupling = s == 0 ? -.125 : .125;
        EXPECT_EQ(matrix.apply(s, {1., 0.}), (Vector{-.25, coupling}));
        // Satellite gap 1.25 - 2(.25), hole repulsion .5, two attractions -.25.
        EXPECT_EQ(matrix.apply(s, {0., 1.}), (Vector{coupling, .75}));
    }
}

TEST_F(Uadc3IpFixture, DimensionCountsEachLikeSpinPairOnce)
{
    xt::xtensor<double, 2> c = xt::zeros<double>({4, 4});
    for (int i = 0; i < 4; ++i)
    {
        c(i, i) = 1.;
    }
    eri = xt::zeros<double>({4, 4, 4, 4});
    const SpinOrbitalIntegrals g(eri, c, c, 2, 1);
    Uadc3Ip matrix(g, 3, {-1., -1., -1., 1., 1., 1., 1., 1.});
    EXPECT_EQ(matrix.dimension(0), 2 + 2 + 3 * 2);
    EXPECT_EQ(matrix.dimension(1), 1 + 2 * 2);
}

TEST_F(Uadc3IpFixture, SolvePreservesNegativeDegenerateRemovalEnergies)
{
    // Noninteracting limit. One positive occupied energy for each spin.
    const SpinOrbitalIntegrals g(eri, identity, identity, 1, 1);
    const auto roots = Uadc3Ip(g, 2, eps).solve(2);
    EXPECT_EQ(roots.energy_ev, Vector(2, -.25 * units::kHartreeInEv));
    EXPECT_EQ(roots.removed_spin, (std::vector<std::string>{"alpha", "beta"}));
    EXPECT_EQ(roots.residual_norm_ha, Vector(2, 0.));
}

TEST_F(Uadc3IpFixture, ConstructorRejectsDegenerateReference)
{
    const SpinOrbitalIntegrals g(eri, identity, identity, 1, 1);
    eps[2] = eps[0];
    EXPECT_THROW((Uadc3Ip{g, 2, eps}), std::invalid_argument);
}

TEST_F(Uadc3IpFixture, ApplyRejectsWrongDimension)
{
    const SpinOrbitalIntegrals g(eri, identity, identity, 1, 1);
    Uadc3Ip matrix(g, 2, eps);
    EXPECT_THROW((void)matrix.apply(1, {1.}), std::invalid_argument);
}
} // namespace
} // namespace ATV::cpu::scf::internal
