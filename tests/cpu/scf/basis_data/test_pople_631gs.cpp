/// @file tests/cpu/scf/basis_data/test_pople_631gs.cpp
/// @brief Unit test of `basis_data::pople_631gs()`
///        (cpu/scf/basis_data/pople_631gs.h): the static 6-31G* table carries
///        the third period. No SCF.

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/basis_data/pople_631gs.h"

#include "cpu/scf/basis_data/basis_table_helpers.h"

using namespace ATV;
using atv_test::basis_data::expect_rows_non_empty;

// ── Third period (Z = 11–18) and K/Ca (Z = 19–20, defined in PySCF's
//    6-31G family) ──

TEST(Pople631gs, Pople631gsCarriesThirdPeriodAndKCaRows) {
    expect_rows_non_empty(cpu::scf::basis_data::pople_631gs(), 11, 20);
}
