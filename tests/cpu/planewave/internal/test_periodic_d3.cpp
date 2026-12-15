/// @file tests/cpu/planewave/internal/test_periodic_d3.cpp
/// @brief Unit tests of host periodic D3 (cpu/planewave/internal/
///        periodic_d3.h): image bounds, species tables, and the energy
///        derivatives of `periodic_d3` (suite `PeriodicD3`).
#include <gtest/gtest.h>

#include <cmath>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/planewave/internal/periodic_d3.h"

using namespace ATV;
using namespace ATV::cpu::pw::internal;

namespace {
/// Skew-cell water molecule; the first H lies outside the cell.
cpu::Frame skew_water() {
    cpu::Frame frame(3);
    Mat3 cell{};
    cell(0, 0) = 5.4;
    cell(1, 1) = 5.2;
    cell(2, 2) = 5.1;
    cell(0, 1) = .31;
    cell(0, 2) = .23;
    cell(1, 2) = .18;
    frame.box.set_cell(cell);
    const double positions[3][3] = {
        {7.95, 1.57, 1.67}, {1.43, 1.20, 1.29}, {1.09, 2.04, 1.75}};
    for (int atom = 0; atom < 3; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = atom == 1 ? 8 : 1;
        frame.span(kAtom_x)[atom] = positions[atom][0];
        frame.span(kAtom_y)[atom] = positions[atom][1];
        frame.span(kAtom_z)[atom] = positions[atom][2];
    }
    return frame;
}
} // namespace

TEST(D3Geometry, ConstructorCentresOddTranslationGrids) {
    const D3Geometry geometry(skew_water());
    int images = 1, capacity = 1;
    for (int axis = 0; axis < 3; ++axis) {
        EXPECT_EQ(geometry.pair_extent[axis] % 2, 1);
        EXPECT_EQ(geometry.coordination_extent[axis] % 2, 1);
        EXPECT_LE(geometry.coordination_extent[axis],
                  geometry.pair_extent[axis]);
        images *= geometry.pair_extent[axis];
        capacity *= geometry.coordination_extent[axis];
    }
    ASSERT_EQ(int(geometry.shifts.size()), images);
    EXPECT_EQ(geometry.capacity, capacity);
    EXPECT_EQ(geometry.shifts[images / 2].norm_squared(), 0);
    // The first H is wrapped back into the cell.
    EXPECT_LT(geometry.positions[0][0] * units::kBohrInAngstrom, 6.0);
}

TEST(D3Geometry, ConstructorRejectsCellWithoutVolume) {
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    EXPECT_THROW(D3Geometry{frame}, std::invalid_argument);
}

TEST(D3Species, ConstructorBuildsOrderedPairTables) {
    const D3Species tables(skew_water());
    ASSERT_EQ(tables.count, 2);
    EXPECT_EQ(tables.species, (std::vector<int>{0, 1, 0}));
    const auto& hh = tables.pairs[0];
    const auto& oh = tables.pairs[1 * 2 + 0];
    const auto& ho = tables.pairs[0 * 2 + 1];
    EXPECT_EQ(hh.count, 4);
    EXPECT_EQ(oh.count, 6);
    EXPECT_DOUBLE_EQ(oh.radius, ho.radius);
    EXPECT_DOUBLE_EQ(oh.covalent, ho.covalent);
    for (int ref = 0; ref < oh.count; ++ref) {
        EXPECT_DOUBLE_EQ(oh.c6[ref], ho.c6[ref]);
        EXPECT_DOUBLE_EQ(oh.left[ref], ho.right[ref]);
    }
}

TEST(D3Species, ConstructorRejectsElementWithoutReferences) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(5);
    frame.span(kAtom_atomic_number)[0] = 2;
    EXPECT_THROW(D3Species{frame}, std::invalid_argument);
}

TEST(PeriodicD3, PeriodicD3ForcesAreNegativeEnergyGradient) {
    for (auto damping : {pw::D3Damping::zero, pw::D3Damping::bj}) {
        const pw::D3 model{damping, true};
        auto frame = skew_water();
        const auto term = periodic_d3(frame, model);
        constexpr double step = 1e-4; // Å
        for (int atom = 0; atom < 3; ++atom) {
            auto& x = frame.span(kAtom_x)[atom];
            x += step;
            const double upper = periodic_d3(frame, model).energy_ha;
            x -= 2 * step;
            const double lower = periodic_d3(frame, model).energy_ha;
            x += step;
            const double gradient =
                (upper - lower) / (2 * step * units::kAngstromInBohr);
            EXPECT_NEAR(term.forces_ha_bohr[atom][0], -gradient, 1e-9);
        }
    }
}

TEST(PeriodicD3, PeriodicD3PreservesSelfImageVirialAndTranslation) {
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 8;
    auto evaluate = [&](double length, bool atm) {
        frame.box = cpu::Box::cubic(length);
        return periodic_d3(frame, {pw::D3Damping::bj, atm});
    };
    const auto full = evaluate(5, true);
    const auto pair = evaluate(5, false);
    // A lone atom feels only its own images: the ATM virial is the strain
    // derivative of the ATM energy.
    const double trace = 3 * (full.virial_ha[0] - pair.virial_ha[0]);
    EXPECT_GT(std::abs(trace), 1e-9);
    auto atm = [&](double length) {
        return evaluate(length, true).energy_ha
               - evaluate(length, false).energy_ha;
    };
    EXPECT_NEAR(trace, -(atm(5.00005) - atm(4.99995)) / 2e-5, 1e-11);
    EXPECT_EQ(full.forces_ha_bohr[0], (std::array<double, 3>{}));
    frame.span(kAtom_x)[0] += 5;
    EXPECT_DOUBLE_EQ(evaluate(5, true).energy_ha, full.energy_ha);
}

TEST(PeriodicD3, PeriodicD3RejectsCoincidentAtoms) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(6.);
    for (int atom = 0; atom < 2; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = 1;
        frame.span(kAtom_x)[atom] = .75;
        frame.span(kAtom_y)[atom] = 1.;
        frame.span(kAtom_z)[atom] = 2.;
    }
    EXPECT_THROW(periodic_d3(frame, {pw::D3Damping::bj, false}),
                 std::invalid_argument);
}
