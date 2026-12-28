#include "atomiverse/cpu/scf/internal/casscf_gradient.h"
#include <gtest/gtest.h>

TEST(CasscfGradient, CasscfWeightCountsKetPermutationsAndFourCentres) {
    using ATV::cpu::scf::internal::casscf_weight;
    const xt::xtensor<double, 2> p = {{2., 1.}, {1., .5}},
                                 d = {{3., .5}, {.5, 2.}};
    // Direct 01|01 = 1 - 1, exchange 00|11 = 3*.5 + 2*1.5.
    EXPECT_DOUBLE_EQ(casscf_weight(p, d, 0, 1, 0, 1, .25), -4.);
    EXPECT_DOUBLE_EQ(casscf_weight(p, d, 0, 1, 1, 0, .25), .5);
    EXPECT_DOUBLE_EQ(casscf_weight(p, d, 0, 0, 0, 0, .25), 8.5);
}
