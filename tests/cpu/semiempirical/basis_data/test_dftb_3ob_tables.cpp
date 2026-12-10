/// @file tests/cpu/semiempirical/basis_data/test_dftb_3ob_tables.cpp
/// @brief Unit tests of the generated 3ob Slater–Koster tables
///        (cpu/semiempirical/basis_data/dftb_3ob_tables.h).

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_tables.h"

using namespace ATV::cpu::semiempirical;

TEST(Dftb3obTables, SkHhStoresFullPrecisionSkfLiteral) {
    // 17-significant-digit SKF literal from tools/gen_dftb_3ob_tables.py
    // (dftb_3ob_tables.h kDftb3obSk_HH[0].h_ss).
    EXPECT_EQ(basis_data::kDftb3obSk_HH[0].h_ss, -5.8561907684890002e-01);
}
