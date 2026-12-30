#include "atomiverse/cpu/scf/internal/ccsd_t_gradient.h"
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
TEST(CcsdLambda, UpdateIncludesFixedTriplesDerivative)
{
    // PySCF 2.15.1 ccsd_t_lambda.update_lambda with the all-electron
    // density fixture's ERI, C, diagonal Fock and initial L=T.
    const auto water = atv_test::Reference::load<atv_test::DensityWater>("ccsd_density_water");
    const auto right = water.cycle(water.full);
    internal::TriplesResponse response;
    static_cast<void>(right.triples(&response));
    internal::CcsdLambda left(right, &response);
    auto l1 = right.t1;
    auto l2 = right.t2;
    EXPECT_GT(left.update(l1, l2), 0.);
    left.mix(l1, l2, nullptr);
    EXPECT_NEAR(l1(3, 0), .01192756086913767, 1e-9);
    EXPECT_NEAR(l2(2, 2, 1, 1), -.07724259459760502, 1e-9);
    EXPECT_NEAR(l2(4, 4, 0, 0) - water.full.first2.at(96), -.0007636942477900109, 1e-9);
}
TEST(CcsdLambda, UpdateRejectsWrongSpace)
{
    const auto water = atv_test::Reference::load<atv_test::DensityWater>("ccsd_density_water");
    const auto right = water.cycle(water.full);
    internal::CcsdLambda left(right);
    EXPECT_THROW(left.update({{0.}}, right.t2), std::invalid_argument);
}
} // namespace
