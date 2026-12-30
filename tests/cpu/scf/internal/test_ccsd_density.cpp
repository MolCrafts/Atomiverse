#include "ccsd_density_helpers.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::scf;
TEST(CcsdLambda, DensityMatchesBothOrdersAtFixedAmplitudes)
{
    const auto water = atv_test::Reference::load<atv_test::DensityWater>("ccsd_density_water");
    auto c = xt::xtensor<double, 2>::from_shape({7, 7});
    std::copy_n(water.coeff.data(), c.size(), c.data());
    for (const auto* pin : {&water.full, &water.frozen})
    {
        auto right = water.cycle(*pin);
        internal::CcsdLambda left(right);
        auto l1 = right.t1;
        auto l2 = right.t2;
        std::copy_n(pin->l1.data(), l1.size(), l1.data());
        std::copy_n(pin->l2.data(), l2.size(), l2.data());
        left.update(l1, l2);
        const auto result = left.density(c, static_cast<int>(pin->energies.at(0)));
        for (std::size_t i = 0; i < result.rdm1.size(); ++i)
        {
            EXPECT_NEAR(result.rdm1.data()[i], pin->d.at(i), 1e-9);
        }
        for (std::size_t i = 0; i < result.rdm2.size(); ++i)
        {
            EXPECT_NEAR(result.rdm2.data()[i], pin->g.at(i), 1e-9);
        }
    }
}
TEST(CcsdLambda, DensityIncludesBothElectronsWithoutVirtuals)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::ones<double>({1, 1, 1, 1});
    SlaterDeterminant det(xt::eye<double>(1), {-1}, {1}, 1);
    CcsdSpatialCycle right(ints.view(), det, -2, 0);
    const auto result = internal::CcsdLambda(right).density(xt::eye<double>(1), 0);
    EXPECT_DOUBLE_EQ(result.rdm1(0, 0), 2);
    EXPECT_DOUBLE_EQ(result.rdm2(0, 0, 0, 0), 2);
}
} // namespace
