#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/fitted_casci.h"
#include "atomiverse/cpu/scf/internal/integrals.h"

namespace
{
using namespace ATV::cpu::scf;

TEST(FittedCasci, FittedCasciEliminatesCoreWithExchange)
{
    internal::IntegralWorkspace ints;
    ints.n_basis = 2;
    ints.Hcore = {{-3., 0.}, {0., -1.}};
    ints.V_nuc = 2.;
    const xt::xtensor<double, 2> c = xt::eye<double>(2);
    const RealMatrix pairs{{1.}, {.25}, {.25}, {.5}};
    const auto projected = internal::fitted_casci(ints, c, 1, 1, pairs);
    // E0 = 2 - 6 + 1, h11 = -1 + 2(1)(1/2) - (1/4)^2, (11|11) = (1/2)^2.
    EXPECT_EQ(projected.core, -3.);
    EXPECT_EQ(projected.h(0, 0), -1. / 16);
    EXPECT_EQ(projected.g(0, 0, 0, 0), .25);
}

TEST(FittedCasci, FittedCasciKeepsOnlyNucleiOutsideFullSpace)
{
    internal::IntegralWorkspace ints;
    ints.n_basis = 2;
    ints.Hcore = {{-3., 0.}, {0., -1.}};
    ints.V_nuc = 2.;
    const xt::xtensor<double, 2> c = xt::eye<double>(2);
    const RealMatrix pairs{{1., 0.}, {.25, -.5}, {.25, -.5}, {.5, 1.}};
    const auto projected = internal::fitted_casci(ints, c, 0, 2, pairs);
    EXPECT_EQ(projected.core, 2.);
    EXPECT_EQ(projected.h(1, 1), -1.);
    // (01|11) = (1/4)(1/2) - 1/2. The pair order does not change the integral.
    EXPECT_EQ(projected.g(0, 1, 1, 1), -.375);
    EXPECT_EQ(projected.g(1, 1, 1, 0), -.375);
    EXPECT_EQ(projected.g(0, 0, 1, 1), .5);
    EXPECT_EQ(projected.g(0, 1, 0, 1), .3125);
}

TEST(FittedCasci, FittedCasciRejectsWrongRowsAndMissingAuxiliaryColumns)
{
    internal::IntegralWorkspace ints;
    ints.n_basis = 2;
    ints.Hcore = {{-3., 0.}, {0., -1.}};
    const xt::xtensor<double, 2> c = xt::eye<double>(2);
    const RealMatrix short_column = xt::zeros<double>({3, 1});
    const RealMatrix empty = xt::zeros<double>({4, 0});
    EXPECT_THROW(internal::fitted_casci(ints, c, 1, 1, short_column), std::invalid_argument);
    EXPECT_THROW(internal::fitted_casci(ints, c, 1, 1, empty), std::invalid_argument);
}
} // namespace
