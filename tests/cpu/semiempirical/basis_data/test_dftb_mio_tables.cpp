/// @file tests/cpu/semiempirical/basis_data/test_dftb_mio_tables.cpp
/// @brief Unit tests of the DFTB mio element table
///        (cpu/semiempirical/basis_data/dftb_mio_tables.h).

#include <cstddef>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(DftbMioTables, ElementsCoverHcno) {
    EXPECT_EQ(kDftbNElements, 4u);
    int mask = 0;
    for (std::size_t i = 0; i < kDftbNElements; ++i)
        mask |= (1 << kDftbElements[i].z);
    EXPECT_TRUE(mask & (1 << 1));
    EXPECT_TRUE(mask & (1 << 6));
    EXPECT_TRUE(mask & (1 << 7));
    EXPECT_TRUE(mask & (1 << 8));
}
