/// @file tests/cpu/scf/basis_data/test_def2_tzvp.cpp
/// @brief Unit test of `basis_data::def2_tzvp()`
///        (cpu/scf/basis_data/def2_tzvp.h): the static def2-TZVP table carries
///        the third period. No SCF.

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/basis_data/def2_tzvp.h"

#include "cpu/scf/basis_data/basis_table_helpers.h"

using namespace ATV;
using atv_test::basis_data::expect_rows_non_empty;

// ── Third period (Z = 11–18) ──

TEST(Def2Tzvp, Def2TzvpCarriesThirdPeriodRows) {
    expect_rows_non_empty(cpu::scf::basis_data::def2_tzvp(), 11, 18);
}
