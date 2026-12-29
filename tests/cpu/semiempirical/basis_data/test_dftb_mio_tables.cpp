/// @file tests/cpu/semiempirical/basis_data/test_dftb_mio_tables.cpp
/// @brief Unit tests of the DFTB mio element table
///        (cpu/semiempirical/basis_data/dftb_mio_tables.h).

#include <cstddef>

#include <iterator>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(DftbMioTables, ElementsCoverHcno)
{
    EXPECT_EQ(std::size(kDftbElements), 4u);
    int mask = 0;
    for (const auto& row : kDftbElements)
        mask |= (1 << row.z);
    EXPECT_TRUE(mask & (1 << 1));
    EXPECT_TRUE(mask & (1 << 6));
    EXPECT_TRUE(mask & (1 << 7));
    EXPECT_TRUE(mask & (1 << 8));
}
