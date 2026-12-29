#include "ccsd_density_helpers.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::scf;

TEST(CcsdLambda, UpdateMatchesFirstLeftStep)
{
    const auto water = atv_test::Reference::load<atv_test::DensityWater>("ccsd_density_water");
    for (const auto* pin : {&water.full, &water.frozen})
    {
        auto right = water.cycle(*pin);
        internal::CcsdLambda left(right);
        auto l1 = right.t1;
        auto l2 = right.t2;
        EXPECT_GT(left.update(l1, l2), 0);
        left.mix(l1, l2, nullptr);
        for (std::size_t i = 0; i < l1.size(); ++i)
        {
            EXPECT_NEAR(l1.data()[i], pin->first1.at(i), 1e-9);
        }
        for (std::size_t i = 0; i < l2.size(); ++i)
        {
            EXPECT_NEAR(l2.data()[i], pin->first2.at(i), 1e-9);
        }
    }
}
TEST(CcsdLambda, UpdateRejectsWrongSpace)
{
    const auto water = atv_test::Reference::load<atv_test::DensityWater>("ccsd_density_water");
    const auto right = water.cycle(water.full);
    internal::CcsdLambda left(right);
    EXPECT_THROW(left.update({{0.}}, right.t2), std::invalid_argument);
}
} // namespace
