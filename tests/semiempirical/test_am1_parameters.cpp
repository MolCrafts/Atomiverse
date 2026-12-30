/// @file tests/semiempirical/test_am1_parameters.cpp
/// @brief Unit tests of semiempirical/am1_parameters.h: every row returned by
///        `am1_parameter` carries derived columns (`eisol`, `dd`, `qq`, `am`,
///        `ad`, `aq`) equal to MOPAC `calpar.F90` of its own parameters.

#include <gtest/gtest.h>

#include "atomiverse/semiempirical/am1_parameters.h"

#include "semiempirical/calpar_helpers.h"

using atv_test::semiempirical::expect_row_matches_calpar;

TEST(Am1Parameters, Am1ParameterRowsMatchCalparDerivedColumns)
{
    int rows = 0;
    for (int z = 1; z <= 100; ++z)
    {
        const auto* p = ATV::semiempirical::am1_parameter(z);
        if (p == nullptr)
            continue;
        ++rows;
        expect_row_matches_calpar(*p);
    }
    EXPECT_GT(rows, 30) << "AM1 table unexpectedly small";
}
