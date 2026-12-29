/// @brief Analytic pair densities and projected residuals.
#include "atomiverse/cpu/scf/internal/cc_pair_domains.h"

#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

namespace
{
using ATV::cpu::scf::internal::CcPairDomains;
using Doubles = CcPairDomains::Doubles;

TEST(CcPairDomains, ConstructorNormalizesDiagonalPairsAndUsesStrictCutoff)
{
    // M = I gives G = I on the diagonal and 2I off it.
    Doubles m = xt::zeros<double>({2, 2, 2, 2});
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            for (int a = 0; a < 2; ++a)
                m(i, j, a, a) = 1.;
        }
    }
    CcPairDomains domains(m, 1.);
    EXPECT_EQ(domains.ranks(), (std::vector<int>{0, 2, 0}));
    domains.project(m);
    EXPECT_DOUBLE_EQ(m(0, 0, 1, 1), 0.);
    EXPECT_DOUBLE_EQ(m(0, 1, 1, 1), 1.);
}

TEST(CcPairDomains, ConstructorRetainsNullModesAtZeroCutoff)
{
    Doubles m = xt::zeros<double>({1, 1, 2, 2});
    CcPairDomains domains(m, 0.);
    EXPECT_EQ(domains.ranks(), (std::vector<int>{2}));
}

TEST(CcPairDomains, ConstructorRejectsInvalidOccupations)
{
    Doubles m = xt::zeros<double>({1, 1, 2, 2});
    for (double x : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(CcPairDomains(m, x), std::invalid_argument);
}

TEST(CcPairDomains, ConstructorRejectsNonfiniteAmplitudes)
{
    Doubles m = xt::zeros<double>({1, 1, 2, 2});
    m(0, 0, 1, 1) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(CcPairDomains(m, 1.), std::invalid_argument);
}

TEST(CcPairDomains, ProjectSharesTheReverseTranspose)
{
    // M_10 = e0 e1ᵀ gives G = diag(2,2,0).
    Doubles m = xt::zeros<double>({2, 2, 3, 3});
    m(1, 0, 0, 1) = m(0, 1, 1, 0) = 1.;
    CcPairDomains domains(m, 1.);
    EXPECT_EQ(domains.ranks(), (std::vector<int>{0, 2, 0}));
    m(1, 0, 1, 2) = m(0, 1, 2, 1) = 3.;
    domains.project(m);
    EXPECT_DOUBLE_EQ(m(0, 1, 1, 0), 1.);
    EXPECT_DOUBLE_EQ(m(0, 1, 0, 1), 0.);
    EXPECT_DOUBLE_EQ(m(1, 0, 1, 2), 0.);
    EXPECT_DOUBLE_EQ(m(0, 1, 2, 1), 0.);
}

TEST(CcPairDomains, UpdateProjectsBeforeAndAfterPreconditioning)
{
    // M = ones, so P = M/2. D ⊙ J = -2 e0 e0ᵀ. Each projected residual
    // is -1/2, and each increment is (1/2 + 2/3 + 1/4)/8 = 17/96.
    Doubles m = xt::ones<double>({1, 1, 2, 2});
    CcPairDomains domains(m, 1.);
    Doubles current = xt::zeros<double>({1, 1, 2, 2});
    Doubles proposal = current;
    proposal(0, 0, 0, 0) = 1.;
    Doubles d = {{{{-2., -3.}, {-3., -4.}}}};
    EXPECT_NEAR(domains.update(current, d, proposal), 0.5, 1e-14);
    for (double value : proposal)
        EXPECT_NEAR(value, 17. / 96., 1e-14);
}
} // namespace
