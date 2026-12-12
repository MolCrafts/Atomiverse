/// @file tests/semiempirical/test_rm1_parameters.cpp
/// @brief Unit tests of semiempirical/rm1_parameters.h: `rm1_has_parameter`
///        covers the v1 elements, `rm1_parameter` returns RM1's own rows
///        (not AM1's), every row carries derived columns equal to MOPAC
///        `calpar.F90` of its own parameters, and RM1 oxygen's `eisol` is not
///        AM1's value shifted by the one-electron change (the RM1 ΔHf(H2O)
///        fossil).

#include <cmath>

#include <gtest/gtest.h>

#include "atomiverse/semiempirical/am1_parameters.h"
#include "atomiverse/semiempirical/rm1_parameters.h"

#include "semiempirical/calpar_helpers.h"

using atv_test::semiempirical::expect_row_matches_calpar;

TEST(Rm1Parameters, Rm1HasParameterCoversHcoNotHe) {
    EXPECT_TRUE(ATV::semiempirical::rm1_has_parameter(1));
    EXPECT_TRUE(ATV::semiempirical::rm1_has_parameter(6));
    EXPECT_TRUE(ATV::semiempirical::rm1_has_parameter(8));
    EXPECT_FALSE(
        ATV::semiempirical::rm1_has_parameter(2)); // He not in v1 table
}

TEST(Rm1Parameters, Rm1ParameterReturnsRm1ValuesNotAm1) {
    const auto* h = ATV::semiempirical::rm1_parameter(1);
    ASSERT_NE(h, nullptr);
    EXPECT_NEAR(h->uss, -11.960677, 1e-6);
    const auto* c = ATV::semiempirical::rm1_parameter(6);
    ASSERT_NE(c, nullptr);
    EXPECT_NE(c->uss, ATV::semiempirical::am1_parameter(6)->uss);
}

TEST(Rm1Parameters, Rm1ParameterRowsMatchCalparDerivedColumns) {
    int rows = 0;
    for (int z = 1; z <= 100; ++z) {
        const auto* p = ATV::semiempirical::rm1_parameter(z);
        if (p == nullptr)
            continue;
        ++rows;
        expect_row_matches_calpar(*p);
    }
    EXPECT_EQ(rows, 6) << "RM1 v1 coverage is H, C, N, O, P, S";
}

TEST(Rm1Parameters, Rm1ParameterOxygenEisolIsNotTheAm1Shift) {
    const auto* o_rm1 = ATV::semiempirical::rm1_parameter(8);
    const auto* o_am1 = ATV::semiempirical::am1_parameter(8);
    ASSERT_NE(o_rm1, nullptr);
    ASSERT_NE(o_am1, nullptr);

    // The fossil: AM1's eisol shifted by the one-electron change only.
    const double am1_shift = o_am1->eisol
                             + o_rm1->ios * (o_rm1->uss - o_am1->uss)
                             + o_rm1->iop * (o_rm1->upp - o_am1->upp);
    EXPECT_NEAR(am1_shift, -312.8526806, 1.0e-6) << "fossil reconstructed";
    EXPECT_GT(std::abs(o_rm1->eisol - am1_shift), 0.5)
        << "RM1 eisol must not be AM1's shifted by uss/upp alone";
    EXPECT_NEAR(o_rm1->eisol, -312.0403541, 1.0e-6)
        << "MOPAC calpar value [eV]";
}
