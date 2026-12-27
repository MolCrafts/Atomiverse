/// @file tests/cpu/planewave/internal/test_periodic_d2.cpp
/// @brief Unit tests of host periodic D2 (cpu/planewave/internal/
///        periodic_d2.h): species pair parameters and the energy derivatives
///        of `periodic_d2`. Suites `D2Species` and `PeriodicD2` (free
///        function).
#include <gtest/gtest.h>

#include <array>
#include <cmath>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/planewave/internal/periodic_d2.h"

using namespace ATV;
using namespace ATV::cpu::pw::internal;

namespace {
/// Skew-cell water molecule; the first H lies outside the cell.
cpu::Frame skew_water() {
    cpu::Frame frame(3);
    Mat3 cell{};
    cell(0, 0) = 4.4;
    cell(1, 1) = 4.2;
    cell(2, 2) = 4.0;
    cell(0, 1) = .31;
    cell(0, 2) = .23;
    cell(1, 2) = .18;
    frame.box.set_cell(cell);
    const double positions[3][3] = {
        {4.96, 1.51, 1.67}, {4.10, 1.20, 1.29}, {3.76, 2.04, 1.75}};
    for (int atom = 0; atom < 3; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = atom == 1 ? 8 : 1;
        frame.span(kAtom_x)[atom] = positions[atom][0];
        frame.span(kAtom_y)[atom] = positions[atom][1];
        frame.span(kAtom_z)[atom] = positions[atom][2];
    }
    return frame;
}

/// The regression's parameters: s6 = 0.82, 17.3 Bohr, replaced H and O.
const pw::D2 kModel{0.82, 17.3, {{1, {6, 2.1}}, {8, {48, 2.7}}}};
} // namespace

TEST(D2Species, ConstructorMixesScaledParametersInHartree) {
    const pw::D2 model{0.5, 20, {{1, {6, 2.1}}}}; // H replaced, O tabulated
    const D2Species tables(skew_water(), model);
    ASSERT_EQ(tables.count, 2);
    EXPECT_EQ(tables.species, (std::vector<int>{0, 1, 0}));
    const auto oxygen = dispersion::d2_element(8);
    const auto& hh = tables.pairs[0];
    const auto& ho = tables.pairs[0 * 2 + 1];
    const auto& oh = tables.pairs[1 * 2 + 0];
    EXPECT_DOUBLE_EQ(hh.c6, 0.5 * 6 * 0.5); // s6 C6 [Ry → Ha]
    EXPECT_DOUBLE_EQ(hh.radius, 4.2);
    EXPECT_DOUBLE_EQ(ho.c6, 0.5 * std::sqrt(6 * oxygen.c6_ry_bohr6) * 0.5);
    EXPECT_DOUBLE_EQ(ho.radius, 2.1 + oxygen.radius_bohr);
    EXPECT_DOUBLE_EQ(oh.c6, ho.c6);
    EXPECT_DOUBLE_EQ(oh.radius, ho.radius);
}

TEST(D2Species, ConstructorPreservesSubnormalHeteronuclearRatio) {
    // 2^1023 times the smallest subnormal gives 2^-51 Ry for H.
    const double c = 0x1p-1074;
    const D2Species tables(skew_water(),
                           {0x1p1023, 2, {{1, {c, .5}}, {8, {2 * c, .5}}}});
    EXPECT_DOUBLE_EQ(tables.pairs[1].c6, std::sqrt(2.) * 0x1p-52);
    EXPECT_EQ(tables.pairs[2].c6, tables.pairs[1].c6);
}

TEST(D2Species, ConstructorRejectsUnrepresentableScaledCoefficient) {
    for (double value : {1e200, 1e-200})
        EXPECT_THROW(D2Species(skew_water(), {value, 20, {{1, {value, 2}}}}),
                     std::invalid_argument);
}

TEST(D2Species, ConstructorRejectsElementWithoutParameters) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(5);
    frame.span(kAtom_atomic_number)[0] = 87;
    EXPECT_THROW(D2Species(frame, {0.75, 20, {}}), std::invalid_argument);
    EXPECT_NO_THROW(D2Species(frame, {0.75, 20, {{87, {1, 3}}}}));
}

TEST(PeriodicD2, PeriodicD2ForcesAreNegativeEnergyGradient) {
    auto frame = skew_water();
    const auto term = periodic_d2(frame, kModel);
    EXPECT_LT(term.energy_ha, 0);
    constexpr double step = 1e-4; // Å
    const auto columns = std::array{kAtom_x, kAtom_y, kAtom_z};
    for (int atom = 0; atom < 3; ++atom)
        for (int axis = 0; axis < 3; ++axis) {
            auto& r = frame.span(columns[axis])[atom];
            r += step;
            const double upper = periodic_d2(frame, kModel).energy_ha;
            r -= 2 * step;
            const double lower = periodic_d2(frame, kModel).energy_ha;
            r += step;
            const double gradient =
                (upper - lower) / (2 * step * units::kAngstromInBohr);
            EXPECT_NEAR(term.forces_ha_bohr[atom][axis], -gradient, 1e-9);
        }
}

TEST(PeriodicD2, PeriodicD2VirialIsStrainDerivative) {
    // W_ab = −∂E/∂ε_ab: strain positions and cell together, x → x + ε y.
    const auto frame = skew_water();
    const auto term = periodic_d2(frame, kModel);
    auto strained = [&](double epsilon) {
        auto copy = frame;
        auto cell = frame.box.cell();
        for (int column = 0; column < 3; ++column)
            cell(0, column) += epsilon * cell(1, column);
        copy.box.set_cell(cell);
        for (int atom = 0; atom < 3; ++atom)
            copy.span(kAtom_x)[atom] += epsilon * copy.span(kAtom_y)[atom];
        return periodic_d2(copy, kModel).energy_ha;
    };
    constexpr double step = 1e-5;
    // Voigt lane 3 is xy; the virial is symmetric.
    EXPECT_NEAR(term.virial_ha[3],
                -(strained(step) - strained(-step)) / (2 * step), 1e-9);
}

TEST(PeriodicD2, PeriodicD2SumsSelfImagesOnceAndIsTranslationInvariant) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(3);
    frame.span(kAtom_atomic_number)[0] = 8;
    const auto lone = periodic_d2(frame, kModel);
    // One atom: only its own images, each pair ±n counted once.
    const auto& o = kModel.elements.at(8);
    const ATV::pw::internal::d2::D2Pair pair{kModel.scale * o.c6_ry_bohr6 * 0.5,
                                             2 * o.radius_bohr};
    double expected = 0;
    const double a = 3 * units::kAngstromInBohr;
    for (int x = -6; x <= 6; ++x)
        for (int y = -6; y <= 6; ++y)
            for (int z = -6; z <= 6; ++z) {
                const double squared = a * a * (x * x + y * y + z * z);
                if (squared > 0
                    && squared <= kModel.cutoff_bohr * kModel.cutoff_bohr)
                    expected +=
                        0.5 * ATV::pw::internal::d2::pair(pair, squared).energy;
            }
    EXPECT_NEAR(lone.energy_ha, expected, 1e-14);
    EXPECT_EQ(lone.forces_ha_bohr[0], (std::array<double, 3>{}));
    frame.span(kAtom_x)[0] += 3;
    EXPECT_NEAR(periodic_d2(frame, kModel).energy_ha, lone.energy_ha, 1e-14);
}

TEST(PeriodicD2, PeriodicD2RejectsCoincidentAtoms) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(6.);
    for (int atom = 0; atom < 2; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = 1;
        frame.span(kAtom_x)[atom] = .75;
        frame.span(kAtom_y)[atom] = 1.;
        frame.span(kAtom_z)[atom] = 2.;
    }
    EXPECT_THROW(periodic_d2(frame, kModel), std::invalid_argument);
}
