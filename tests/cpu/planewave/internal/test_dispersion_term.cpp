/// @file tests/cpu/planewave/internal/test_dispersion_term.cpp
/// @brief Unit tests of the PW dispersion-term helpers (cpu/planewave/
///        internal/dispersion_term.h). Suite `DispersionTerm`.
#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/planewave/internal/dispersion_term.h"

using namespace ATV;
using namespace ATV::cpu::pw::internal;

TEST(DispersionTerm, ValidateDispersionRequiresPbeForD3) {
    const pw::D3 d3{pw::D3Damping::bj, false};
    EXPECT_NO_THROW(validate_dispersion(d3, cpu::xc::XCType::PBE));
    EXPECT_NO_THROW(validate_dispersion({}, cpu::xc::XCType::LSDA));
    EXPECT_THROW(validate_dispersion(d3, cpu::xc::XCType::LSDA),
                 std::invalid_argument);
    EXPECT_THROW(validate_dispersion(d3, cpu::xc::XCType::PBEsol),
                 std::invalid_argument);
}

TEST(DispersionTerm, AddDispersionEnergyUpdatesHartreeAndRydberg) {
    cpu::pw::PWResult result;
    result.energy_ha = -10;
    result.energy = -20;
    add_dispersion_energy(-0.25, result);
    EXPECT_DOUBLE_EQ(result.energy_ha, -10.25);
    EXPECT_DOUBLE_EQ(result.energy, -20.5);
}

TEST(DispersionTerm, AddDispersionDerivativesConvertsToFrameUnits) {
    const std::vector<double> forces_ha_bohr{1, 0, -2, 0.5, 0, 0};
    const std::array<double, 6> virial{1, 2, 3, 4, 5, 6};
    std::vector<std::array<double, 3>> forces(2, {1, 1, 1});
    std::array<double, 6> stress{};
    add_dispersion_derivatives(8, forces_ha_bohr.data(), virial.data(), &forces,
                               &stress);
    const double f = units::kHartreePerBohrInEvPerAngstrom;
    EXPECT_DOUBLE_EQ(forces[0][0], 1 + f);
    EXPECT_DOUBLE_EQ(forces[0][2], 1 - 2 * f);
    EXPECT_DOUBLE_EQ(forces[1][0], 1 + 0.5 * f);
    for (int lane = 0; lane < 6; ++lane)
        EXPECT_DOUBLE_EQ(stress[lane], virial[lane] * units::kHartreeInEv / 8);
    // Null outputs are skipped.
    add_dispersion_derivatives(8, nullptr, nullptr, nullptr, nullptr);
}
