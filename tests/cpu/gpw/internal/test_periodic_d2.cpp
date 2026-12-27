/// @file tests/cpu/gpw/internal/test_periodic_d2.cpp
#include "atomiverse/cpu/gpw/internal/periodic_d2.h"
#include "atomiverse/cpu/planewave/internal/periodic_d2.h"
#include "d2_helpers.h"
#include <gtest/gtest.h>

using namespace ATV;
using cpu::gpw::internal::periodic_d2;

TEST(PeriodicD2, PeriodicD2GpwMatchesDirectSumForWrappedMixedImages) {
    cpu::Frame frame(3);
    frame.box = cpu::Box::orthorhombic(5, 6, 7);
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_atomic_number)[i] = i == 1 ? 8 : 1;
        frame.span(kAtom_x)[i] = 4.7 + i * 2.2;
        frame.span(kAtom_y)[i] = -1.3 * i;
        frame.span(kAtom_z)[i] = 1.8 * i;
    }
    const pw::D2 model{0.75, 18, {{1, {5, 1.9}}, {8, {24, 2.5}}}};
    const auto expected = cpu::pw::internal::periodic_d2(frame, model);
    const auto actual = periodic_d2(frame, model);
    EXPECT_NEAR(actual.energy_ha, expected.energy_ha, 1e-14);
    for (int i = 0; i < 3; ++i)
        for (int a = 0; a < 3; ++a)
            EXPECT_NEAR(actual.forces_ha_bohr[i][a],
                        expected.forces_ha_bohr[i][a], 1e-14);
    for (int a = 0; a < 6; ++a)
        EXPECT_NEAR(actual.virial_ha[a], expected.virial_ha[a], 1e-14);
}

TEST(PeriodicD2, PeriodicD2GpwCountsSelfAtInclusiveCutoffOnce) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::orthorhombic(5, 7, 8);
    frame.span(kAtom_atomic_number)[0] = 1;
    const double r = 5 * units::kAngstromInBohr;
    const auto term = periodic_d2(frame, {1, r, {{1, {4, r / 2}}}});
    EXPECT_NEAR(term.energy_ha, -1 / std::pow(r, 6), 1e-18);
    EXPECT_NEAR(term.virial_ha[0], -4 * term.energy_ha, 1e-18);
    EXPECT_EQ(term.virial_ha[1], 0);
    EXPECT_EQ(term.forces_ha_bohr[0], (std::array<double, 3>{}));
}

TEST(PeriodicD2, PeriodicD2GpwExcludesNearCoincidencesAndZeroScale) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(8);
    for (int i = 0; i < 2; ++i)
        frame.span(kAtom_atomic_number)[i] = 1;
    frame.span(kAtom_x)[1] = 0.0004;
    EXPECT_EQ(periodic_d2(frame, {1, 6, {}}).energy_ha, 0);
    frame.span(kAtom_x)[1] = 1;
    EXPECT_EQ(periodic_d2(frame, {0, 6, {}}).energy_ha, 0);
}

TEST(PeriodicD2, PeriodicD2IncludesTranslatedCutoffPairsOnlyThroughBoundary) {
    atv_test::check_d2_cutoff([](const auto& frame, const auto& model) {
        return periodic_d2(frame, model).energy_ha;
    });
}

TEST(PeriodicD2, PeriodicD2GpwRejectsNonfinitePair) {
    atv_test::check_d2_overflow(periodic_d2);
}

TEST(PeriodicD2, ValidateD2RejectsOverflowInElectronicFrameUnits) {
    cpu::pw::internal::DispersionTerm term{};
    term.forces_ha_bohr.resize(1);
    for (double* component :
         {&term.energy_ha, &term.virial_ha[5], &term.forces_ha_bohr[0][2]}) {
        *component = -1e307;
        EXPECT_THROW(cpu::gpw::internal::validate_d2(term), std::runtime_error);
        *component = 0;
    }
}
