#include "../../../src/cpu/semiempirical/xtb_basis.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::semiempirical::internal::basis;

TEST(XtbBasis, StoNgExpandsThirdPeriodShells)
{
    // Stewart, JCP 52, 431 (1970), tables I–III. Scaling zeta from
    // one to two multiplies exponents by four and norms by 2^(3/2+l).
    constexpr double first[] = {1.513265591, 1.853180239, 0.5229112225};
    constexpr double weight[] = {-0.03295496352, -0.01434249391, 0.1686596060};
    for (int l = 0; l <= 2; ++l)
    {
        double alpha[4];
        double coeff[4];
        sto_ng(l == 2 ? 3 : 4, 3, l, 2., alpha, coeff);
        const double a = 4 * first[l];
        EXPECT_DOUBLE_EQ(alpha[0], a);
        EXPECT_NEAR(coeff[0],
                    weight[l] * std::pow(2 * a / kPi, 0.75) * std::pow(4 * a, 0.5 * l) / std::sqrt(l == 2 ? 3. : 1.),
                    1e-14);
    }
}

TEST(XtbBasis, StoNgRejectsMissingExpansion)
{
    double alpha[6];
    double coeff[6];
    EXPECT_THROW(sto_ng(2, 3, 2, 1., alpha, coeff), std::runtime_error);
}
} // namespace
