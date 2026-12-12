/// @file tests/cpu/scf/internal/test_sap_data.cpp
/// @brief Unit tests of `cpu::scf::internal::SapAtomicPotential`
///        (cpu/scf/internal/sap_data.h): the tabulated SAP atomic potential
///        `value(r)` limits and the supported-element range. No SCF.

#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/sap_data.h"

using ATV::cpu::scf::internal::SapAtomicPotential;

TEST(SapAtomicPotential, ValueHasCoulombAndScreenedLimitsAndStaysAttractive) {
    const SapAtomicPotential pot(8); // oxygen
    // Near the nucleus: dominated by -Z/r.
    EXPECT_NEAR(pot.value(1e-6) * 1e-6, -8.0, 1e-2);
    // Far away: neutral-atom potential decays to zero (screened).
    EXPECT_NEAR(pot.value(50.0), 0.0, 1e-8);
    // Everywhere in between: attractive (negative).
    for (double r = 0.1; r < 10.0; r += 0.3)
        EXPECT_LT(pot.value(r), 0.0) << "r=" << r;
}

TEST(SapAtomicPotential, ConstructorRejectsUnsupportedElement) {
    EXPECT_THROW(SapAtomicPotential(0), std::invalid_argument);
    EXPECT_THROW(SapAtomicPotential(119), std::invalid_argument);
}
