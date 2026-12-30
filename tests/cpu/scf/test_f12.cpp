#include "atomiverse/cpu/scf/f12.h"
#include "atomiverse/cpu/scf/rhf.h"
#include <gtest/gtest.h>
#include <limits>

namespace ATV::cpu::scf
{
TEST(F12Pairs, ConstructorRequiresFinitePositiveZeta)
{
    RHF rhf{BasisSet::STO3G};
    for (double zeta : {-1., 0., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(F12Pairs(rhf, zeta), std::invalid_argument);
    EXPECT_EQ(F12Pairs(rhf, 0.5).zeta(), 0.5);
}

TEST(F12Pairs, RunRequiresCompletedReference)
{
    RHF rhf{BasisSet::STO3G};
    const F12Pairs pairs(rhf, 1.);
    EXPECT_THROW((void)pairs.run(), std::runtime_error);
}
} // namespace ATV::cpu::scf
