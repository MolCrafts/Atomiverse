#include "atomiverse/cpu/scf/internal/mp2_density.h"

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

namespace
{
using namespace ATV::cpu::scf;

TEST(Mp2Density, Mp2DensityPreservesDistinctPairOrientations)
{
    // One double excitation in an orthonormal basis: (01|01)=1,
    // gap -4, t=-1/4. Transfer 2t² electrons to the virtual.
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
            ints.ERI(i, 1 - i, j, 1 - j) = 1;
    }
    SlaterDeterminant det(xt::eye<double>(2), {-1, 1}, {1, 0}, 1);
    const auto result = internal::mp2_density(ints.view(), det, -1., 2);
    EXPECT_DOUBLE_EQ(result.energy.e_corr, -0.25);
    const auto& d = result.rdm1.at(0);
    EXPECT_DOUBLE_EQ(d(0, 0), 1.875);
    EXPECT_DOUBLE_EQ(d(1, 1), 0.125);
    EXPECT_DOUBLE_EQ(d(0, 1), 0.);
    ASSERT_TRUE(result.rdm2.has_value());
    const auto& g = result.rdm2.value().at(0);
    EXPECT_DOUBLE_EQ(g(0, 1, 0, 1), -0.5);
    EXPECT_DOUBLE_EQ(g(1, 0, 1, 0), -0.5);
    EXPECT_DOUBLE_EQ(g(0, 1, 1, 0), -0.125);
    EXPECT_DOUBLE_EQ(g(0, 0, 1, 1), 0.25);
    EXPECT_DOUBLE_EQ(g(1, 1, 1, 1), 0.);
}

TEST(Mp2Density, Mp2DensityRetainsReferenceWithoutVirtuals)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::ones<double>({1, 1, 1, 1});
    SlaterDeterminant det(xt::eye<double>(1), {-1}, {1}, 1);
    const auto result = internal::mp2_density(ints.view(), det, -2., 2);
    // P=2, d=t=0, Γ=P²/2.
    EXPECT_DOUBLE_EQ(result.rdm1.at(0)(0, 0), 2.);
    ASSERT_TRUE(result.rdm2.has_value());
    EXPECT_DOUBLE_EQ(result.rdm2.value().at(0)(0, 0, 0, 0), 2.);
}

TEST(Mp2Density, SpinCorrelationSelectsTheFreeSpinIndices)
{
    // Antisymmetric αα entries ±1/2 give 2(1/2)²/2 per orbital.
    // Only B[1,0,0,2] contributes to the opposite-spin Grams.
    xt::xtensor<double, 4> aa = xt::zeros<double>({2, 2, 2, 2});
    aa(0, 1, 0, 1) = aa(1, 0, 1, 0) = 0.5;
    aa(1, 0, 0, 1) = aa(0, 1, 1, 0) = -0.5;
    xt::xtensor<double, 4> ab = xt::zeros<double>({2, 1, 2, 3});
    ab(1, 0, 0, 2) = 0.25;
    using Spin = SlaterDeterminant::Spin;
    const auto a = internal::spin_correlation(aa, ab, Spin::alpha);
    const auto b = internal::spin_correlation(xt::zeros<double>({1, 1, 3, 3}), ab, Spin::beta);
    EXPECT_DOUBLE_EQ(a.oo(0, 0), -0.25);
    EXPECT_DOUBLE_EQ(a.oo(1, 1), -0.3125);
    EXPECT_DOUBLE_EQ(a.vv(0, 0), 0.3125);
    EXPECT_DOUBLE_EQ(a.vv(1, 1), 0.25);
    EXPECT_DOUBLE_EQ(b.oo(0, 0), -0.0625);
    EXPECT_DOUBLE_EQ(b.vv(0, 0), 0.);
    EXPECT_DOUBLE_EQ(b.vv(2, 2), 0.0625);
}
} // namespace
