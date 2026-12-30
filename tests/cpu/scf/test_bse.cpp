#include "atomiverse/cpu/scf/bse.h"
#include "atomiverse/cpu/scf/internal/bse.h"
#include "atomiverse/cpu/scf/rhf.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

namespace ATV::cpu::scf
{
TEST(BSE, SolveRequiresConvergedRhf)
{
    const RHF mf(BasisSet::STO3G);
    EXPECT_THROW((void)BSE<RHF>{mf}.solve(), std::runtime_error);
}

TEST(BSE, SingletOccupiedRejectsNonAufbauMasks)
{
    const RealMatrix orbitals = xt::eye<double>(4);
    const RealVector energies = {-2., -1., 1., 2.};
    const SlaterDeterminant ground(orbitals, energies, {1., 1., 0., 0.}, 2);
    const auto promoted = ground.with_occupation(SlaterDeterminant::Spin::alpha, 1, 2);
    const SlaterDeterminant fractional(orbitals, energies, {1., 0.5, 0.5, 0.}, 2);
    EXPECT_EQ(internal::singlet_occupied(ground), 2);
    EXPECT_THROW((void)internal::singlet_occupied(promoted), std::invalid_argument);
    EXPECT_THROW((void)internal::singlet_occupied(fractional), std::invalid_argument);
}

TEST(BSE, SingletBlocksScreenBothExchangeTerms)
{
    // One rank-one Coulomb factor L00=2, L01=1, L11=3.
    // Gap 4 Ha gives dielectric 1+4/4=2. Thus A=4+2-6/2=3,
    // B=2-1/2=1.5. TDA retains the same screened A.
    const RealMatrix factor = {{2., 1.}, {1., 3.}};
    xt::xtensor<double, 4> eri = xt::zeros<double>({2, 2, 2, 2});
    for (int p = 0; p < 2; ++p)
    {
        for (int q = 0; q < 2; ++q)
        {
            for (int r = 0; r < 2; ++r)
            {
                for (int s = 0; s < 2; ++s)
                    eri(p, q, r, s) = factor(p, q) * factor(r, s);
            }
        }
    }
    // G0W0 uses the lower ket triangle of the OV bra block as scratch.
    eri(0, 1, 1, 0) = std::numeric_limits<double>::quiet_NaN();
    const auto [plus, minus] = internal::singlet_blocks(eri, {-2., 2.}, 1, false);
    EXPECT_NEAR(plus(0, 0), 4.5, 1e-14);
    EXPECT_NEAR(minus(0, 0), 1.5, 1e-14);
    const auto [a, empty] = internal::singlet_blocks(eri, {-2., 2.}, 1, true);
    EXPECT_NEAR(a(0, 0), 3., 1e-14);
    EXPECT_EQ(empty.size(), 0U);
}

TEST(BSE, RootsNormalizeCoupledAmplitudes)
{
    // P=8, Q=2: omega=4, q=2p, pq=1. The relative sign of Y matters.
    const auto roots = internal::bse_roots({{8.}}, {{2.}}, 1, 1e-10);
    EXPECT_NEAR(roots.omega(0), 4., 1e-14);
    EXPECT_NEAR(std::abs(roots.X(0, 0)), 1.5 / std::sqrt(2.), 1e-14);
    EXPECT_NEAR(roots.Y(0, 0) / roots.X(0, 0), -1. / 3., 1e-14);
}

TEST(BSE, RootsRejectUnstableResponse)
{
    EXPECT_THROW((void)internal::bse_roots({{1.}}, {{-1.}}, 1, 1e-10), std::runtime_error);
    EXPECT_THROW((void)internal::bse_roots({{1e-11}}, {{1.}}, 1, 1e-10), std::runtime_error);
    EXPECT_THROW((void)internal::bse_roots({{0.}}, {}, 1, 1e-10), std::runtime_error);
}
} // namespace ATV::cpu::scf
