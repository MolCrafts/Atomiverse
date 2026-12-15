/// @file tests/core/dispersion/test_dftd2_parameters.cpp
/// @brief Unit tests of the Grimme D2 table (core/dispersion/
///        dftd2_parameters.h). Suite `Dftd2Parameters` (free function
///        `d2_element`). Table lookups only.
#include <gtest/gtest.h>

#include <stdexcept>

#include "atomiverse/core/dispersion/dftd2_parameters.h"

using namespace ATV::dispersion;

TEST(Dftd2Parameters, D2ElementReturnsQeRowsByAtomicNumber) {
    // QE 7.6 mm_dispersion.f90 vdw_coeffs rows 1, 6, 8, 14 and 86.
    const struct {
        int z;
        double c6, radius;
    } rows[] = {{1, 4.857, 1.892},
                {6, 60.710, 2.744},
                {8, 24.284, 2.536},
                {14, 320.200, 3.243},
                {86, 1964.906, 3.636}};
    for (const auto& row : rows) {
        const auto element = d2_element(row.z);
        EXPECT_DOUBLE_EQ(element.c6_ry_bohr6, row.c6) << row.z;
        EXPECT_DOUBLE_EQ(element.radius_bohr, row.radius) << row.z;
    }
}

TEST(Dftd2Parameters, D2ElementRejectsAtomicNumbersOutsideTable) {
    for (int z : {0, -1, kD2MaxElement + 1})
        EXPECT_THROW(d2_element(z), std::invalid_argument) << z;
}
