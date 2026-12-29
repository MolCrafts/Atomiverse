#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/orbital_hessian.h"
#include "atomiverse/cpu/scf/internal/tda_gradient.h"

using namespace ATV::cpu::scf;

TEST(TdaGradient, CisDifferenceTransfersOneElectron)
{
    const auto d = internal::cis_difference({{0.6}, {0.8}});
    EXPECT_DOUBLE_EQ(d(0, 0), -1);
    EXPECT_DOUBLE_EQ(d(1, 1) + d(2, 2), 1);
    EXPECT_DOUBLE_EQ(d(2, 1), 0.48);
}

TEST(TdaGradient, CisAdjointDividesByOrbitalGapWithoutInteraction)
{
    const SlaterDeterminant det{RealMatrix{{1, 0}, {0, 1}}, RealVector{-1, 2}, RealVector{1, 0}, 1};
    const internal::OrbitalHessian oh{det, xt::zeros<double>({2, 2, 2, 2})};
    EXPECT_DOUBLE_EQ(internal::cis_adjoint(oh, {6})(0), 2);
}

TEST(ResponseDerivative, WeightIncludesOrderedTransitionExchange)
{
    // One promotion 0 -> 1: change in interaction is J01+K01-J00
    // for a singlet. Off-diagonal quartets have multiplicity two or four.
    const xt::xtensor<double, 2> ground = {{2, 0}, {0, 0}};
    const internal::ResponseDerivative cis{RealMatrix{{-1, 0}, {0, 1}}, RealMatrix{{0, 0}, {1, 0}}};
    EXPECT_DOUBLE_EQ(cis.weight(ground, 0, 0, 0, 0), -1);
    EXPECT_DOUBLE_EQ(2 * cis.weight(ground, 0, 0, 1, 1), 1);
    EXPECT_DOUBLE_EQ(4 * cis.weight(ground, 1, 0, 0, 1), 1);
}

TEST(ResponseDerivative, WeightUsesOnlySpinSummedCoulombForLsda)
{
    // Cross term (2*3+1*4)/2 plus transition product 2*3.
    const internal::ResponseDerivative response{RealMatrix{{1, 0}, {0, 3}}, RealMatrix{{2, 0}, {0, 3}},
                                                internal::ResponseDerivative::Kind::Lsda};
    EXPECT_DOUBLE_EQ(response.weight({{2, 0}, {0, 4}}, 0, 0, 1, 1), 11.);
}
