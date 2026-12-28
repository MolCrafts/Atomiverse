#include "atomiverse/cpu/scf/internal/eom_ea_ccsd_pack.h"
#include <gtest/gtest.h>

namespace ATV::cpu::scf::internal
{
namespace
{
using Operator = EomEa;
class EomEa : public testing::Test
{
  protected:
    xt::xtensor<double, 4> eri = xt::zeros<double>({4, 4, 4, 4});
    xt::xtensor<double, 2> s = xt::zeros<double>({2, 2});
    xt::xtensor<double, 4> t = xt::zeros<double>({2, 2, 2, 2});
    xt::xtensor<double, 1> eps = {-3., -1., 2., 4.};
};

TEST_F(EomEa, ApplyContractsIncomingHoleAndKeepsOrderedParticles)
{
    // Loo[0,1] = 1 cancels the Wovov contribution at (1,0,1).
    // Exchange through Wovvo contributes +1 at (1,1,0).
    s(0, 0) = 1;
    eri(0, 2, 0, 1) = 1;
    Operator op(eri, s, t, eps);
    Operator::Vector x(10);
    x[3] = 1;
    EXPECT_EQ(op.apply(x), (Operator::Vector{0, 0, 0, 9, 0, 0, 0, 0, 1, 0}));
}
TEST_F(EomEa, DiagonalMatchesActionOnEveryCoordinate)
{
    for (size_t i = 0; i < eri.size(); ++i)
        eri.data()[i] = 0.001 * i;
    s.fill(0.1);
    t.fill(0.2);
    Operator op(eri, s, t, eps);
    for (size_t i = 0; i < 10; ++i)
    {
        Operator::Vector x(10);
        x[i] = 1;
        EXPECT_NEAR(op.diagonal()[i], op.apply(x)[i], 1e-13);
    }
}
TEST_F(EomEa, ApplyRejectsMissingOrderedPair)
{
    EXPECT_THROW(static_cast<void>(Operator(eri, s, t, eps).apply(Operator::Vector(9))), std::invalid_argument);
}
TEST_F(EomEa, ConstructorRejectsEmptyParticleSpace)
{
    s.resize({2, 0});
    EXPECT_THROW(Operator(eri, s, t, eps), std::invalid_argument);
}
} // namespace
} // namespace ATV::cpu::scf::internal
