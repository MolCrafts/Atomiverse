/// @file tests/cpu/io/test_lammps_real.cpp
/// @brief Unit tests of the LAMMPS `real`-unit conversions of
///        cpu/io/lammps_real.h.
#include <gtest/gtest.h>

#include <cmath>

#include "atomiverse/cpu/io/lammps_real.h"

using namespace ATV::cpu;

TEST(LammpsReal, KcalPerMolToEvMatchesLammpsFactor) {
    EXPECT_NEAR(kcal_per_mol_to_ev(1.0), 1.0 / 23.060547830619026, 1e-15);
    EXPECT_NEAR(kKcalPerMolInEv * 23.060547830619026, 1.0, 1e-15);
}

TEST(LammpsReal, DegreeToRadConvertsDegrees) {
    EXPECT_NEAR(degree_to_rad(109.5), 109.5 * M_PI / 180.0, 1e-15);
}
