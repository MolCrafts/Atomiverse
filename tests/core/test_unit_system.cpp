/// @file tests/core/test_unit_system.cpp
/// @brief Unit tests of core/unit_system.h: the LAMMPS `Update::set_units`
///        rows built by the free function `from_style` into `UnitSystem`
///        (reduced coherence, physical registry values, electric-field
///        conversion, style defaults, `ev_per_cubic_angstrom`, `name`,
///        `time_from_femtoseconds`, `UnitSystem::electronic`), and the free
///        functions `resolve_style_default` and `lambda_thermal`.
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/core/unit_system.h"

using namespace ATV;

// ── from_style / UnitSystem ───────────────────────────────────────────────

TEST(UnitSystem, FromStyleLjIsCoherentReducedUnits) {
    constexpr auto lj = units::from_style(units::Style::lj);
    static_assert(lj.kinetic_energy(2.) == 2.);
    static_assert(lj.velocity_impulse(3.) == 3.);
    EXPECT_DOUBLE_EQ(lj.thermal_energy(1.), 1.);
    EXPECT_DOUBLE_EQ(lj.coulomb_constant(), 1.);
    EXPECT_DOUBLE_EQ(lj.pressure(1.), 1.);
}

TEST(UnitSystem, FromStyleTakesPhysicalValuesFromTheSingleRegistry) {
    const auto real = units::from_style("real");
    const auto metal = units::from_style("metal");
    const auto si = units::from_style("si");
    EXPECT_NEAR(real.kinetic_energy(1.), 2390.057361376673, 1e-9);
    EXPECT_NEAR(metal.kinetic_energy(1.), .00010364269656262175, 1e-17);
    EXPECT_NEAR(real.boltzmann_constant(), .0019872042586408316, 1e-15);
    EXPECT_NEAR(si.coulomb_constant(), 8.9875517923e9, 1e-5);
    EXPECT_NEAR(units::from_style("micro").electric_field(1.), 1000., 1e-10);
    EXPECT_NEAR(units::from_style("nano").electric_field(1.), 160.2176634,
                1e-10);
    for (int s = 0; s < units::kStyleCount; ++s) {
        const auto run = units::from_style(static_cast<units::Style>(s));
        EXPECT_NEAR(run.velocity_impulse(run.kinetic_energy(3.)), 3., 1e-12);
    }
}

TEST(UnitSystem, FromStyleRejectsUnknownStyleName) {
    EXPECT_THROW(units::from_style("unknown"), std::invalid_argument);
}

TEST(UnitSystem, FromStyleElectricFieldConvertsFieldTimesChargeToRunForce) {
    constexpr auto metal =
        units::from_style(units::Style::metal).electric_field;
    constexpr auto real = units::from_style(units::Style::real).electric_field;
    constexpr auto electron =
        units::from_style(units::Style::electron).electric_field;
    static_assert(metal(.03) == .03);
    EXPECT_NEAR(real(.03), .6918164349185708, 1e-14);
    EXPECT_NEAR(real(.06), 1.3836328698371416, 1e-14);
    EXPECT_NEAR(electron(1.), 1.9446903812113616e-10, 1e-23);
}

TEST(UnitSystem, FromStyleSetsTheStyleTimestepAndSkin) {
    EXPECT_DOUBLE_EQ(units::from_style("real").dt, 1.);
    EXPECT_DOUBLE_EQ(units::from_style("metal").dt, .001);
    EXPECT_DOUBLE_EQ(units::from_style("nano").dt, .00045);
    EXPECT_DOUBLE_EQ(units::from_style("real").skin, 2.);
}

TEST(UnitSystem, EvPerCubicAngstromIsInTheRunPressureUnit) {
    // 1 eV/Å³ = 160.2176634 GPa.
    EXPECT_NEAR(units::from_style("metal").ev_per_cubic_angstrom(),
                1.602176634e6, 1e-3);
    EXPECT_NEAR(units::from_style("real").ev_per_cubic_angstrom(),
                1.602176634e11 / 101325., 1e-3);
    EXPECT_DOUBLE_EQ(units::from_style("lj").ev_per_cubic_angstrom(), 1.);
}

TEST(UnitSystem, NameDistinguishesElectronicProfileFromMetal) {
    const auto native = units::UnitSystem::electronic();
    const auto metal = units::from_style(units::Style::metal);
    EXPECT_STREQ(native.name(), "electronic");
    EXPECT_STREQ(metal.name(), "metal");
}

TEST(UnitSystem, TimeFromFemtosecondsUsesTheProfileClock) {
    const auto native = units::UnitSystem::electronic();
    const auto metal = units::from_style(units::Style::metal);
    EXPECT_DOUBLE_EQ(native.time_from_femtoseconds(1.), 1.);
    EXPECT_DOUBLE_EQ(metal.time_from_femtoseconds(1.), .001);
}

// ── resolve_style_default ─────────────────────────────────────────────────

TEST(UnitSystem, ResolveStyleDefaultReplacesOnlyTheSentinel) {
    EXPECT_DOUBLE_EQ(units::resolve_style_default(units::kStyleDefault, 7.),
                     7.);
    EXPECT_DOUBLE_EQ(units::resolve_style_default(2., 7.), 2.);
}

// ── lambda_thermal ────────────────────────────────────────────────────────

TEST(UnitSystem, LambdaThermalUsesTheRunsUnitRow) {
    // lj: h = k = mvv2e = 1, so Λ = 1/sqrt(2π m T).
    const auto lj = units::UnitSystem::lj();
    const double lambda = units::lambda_thermal(1.008, 300.0, lj);
    const double expect = 1.0 / std::sqrt(2.0 * units::pi * 1.008 * 300.0);
    EXPECT_NEAR(lambda, expect, 1e-12);
    // Heavier + hotter shrinks it: Λ ~ 1/sqrt(mT).
    EXPECT_NEAR(units::lambda_thermal(4.032, 300.0, lj), lambda / 2.0, 1e-12);
    EXPECT_NEAR(units::lambda_thermal(1.008, 1200.0, lj), lambda / 2.0, 1e-12);
    // metal: H at 300 K has Λ = h / sqrt(2π m kB T) = 1.00394 Å (CODATA);
    // LAMMPS's real hplanck (95.306976368) gives 1.00327 Å.
    EXPECT_NEAR(units::lambda_thermal(1.008, 300.0, units::from_style("metal")),
                1.003942, 1e-5);
    EXPECT_NEAR(units::lambda_thermal(1.008, 300.0, units::from_style("real")),
                1.0039428976952161, 1e-12);
}
