/// @file tests/cpu/scf/internal/test_scf_types.cpp
/// @brief Unit tests of `cpu::scf::SpinResolution`
///        (cpu/scf/internal/scf_types.h): the constructor turns an electron
///        count and a spin multiplicity into n_alpha / n_beta and rejects a
///        parity mismatch.

#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/scf_types.h"

using namespace ATV;

// H2O singlet (10 electrons, 5/5) and a doublet with 9 electrons (5/4).
TEST(SpinResolution, ConstructorSplitsElectronsByMultiplicity) {
    cpu::scf::SpinResolution singlet(10, 1);
    EXPECT_EQ(singlet.n_alpha, 5);
    EXPECT_EQ(singlet.n_beta, 5);

    cpu::scf::SpinResolution doublet(9, 2);
    EXPECT_EQ(doublet.n_alpha, 5);
    EXPECT_EQ(doublet.n_beta, 4);
}

TEST(SpinResolution, ConstructorRejectsParityMismatch) {
    EXPECT_THROW(cpu::scf::SpinResolution(10, 2), std::invalid_argument);
}
