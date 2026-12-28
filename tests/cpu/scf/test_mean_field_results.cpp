/// @file tests/cpu/scf/test_mean_field_results.cpp
/// @brief Unit tests of `MeanFieldMethod`: the converged orbitals (src/cpu/scf/mean_field_results.cpp).

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

#include "cpu/scf/mean_field_helpers.h"

using namespace ATV;
using namespace ATV::cpu::scf;
using atv_test::scf::make_h2_frame;

TEST(MeanFieldMethod, DeterminantOfAShiftedSolveHoldsPhysicalOrbitalEnergies)
{
    // Symmetry fixes both orbitals of H2, so the shift changes nothing but the loop.
    const auto frame = make_h2_frame();
    RHF plain{BasisSet::STO3G};
    plain.calc_energy(frame);
    RHF shifted{BasisSet::STO3G};
    shifted.set_level_shift(0.5);
    shifted.calc_energy(frame);
    const auto spin = SlaterDeterminant::Spin::alpha;
    const auto& expected = plain.determinant().orbital_energies(spin);
    const auto& got = shifted.determinant().orbital_energies(spin);
    EXPECT_NEAR(got(0), expected(0), 1e-9);
    EXPECT_NEAR(got(1), expected(1), 1e-9);
}
