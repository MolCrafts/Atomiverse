#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/observe/hirshfeld.h"
#include "atomiverse/cpu/units/frame.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace {
using namespace ATV;
using cpu::hirshfeld_charge;
constexpr double b = units::kBohrInAngstrom;

class Hirshfeld : public testing::Test {
  protected:
    cpu::Frame frame{2};
    cpu::DensityGrid grid{1, 1, 1, 0, 0, 0, b, b, b, {1}};
    double beta[3] = {0, 1, 2};
    Hirshfeld() {
        frame.span(kAtom_atomic_number)[0] = 1;
        frame.span(kAtom_atomic_number)[1] = 2;
    }
};

TEST_F(Hirshfeld, HirshfeldChargeWeightsNormalizedProatomsInFrameOrder) {
    const double h = 1 / (1 + 2 * std::pow(2., 1.5));
    const auto q = hirshfeld_charge(frame, grid, beta);
    ASSERT_EQ(q.size(), 2u);
    EXPECT_NEAR(q[0], 1 - h, 1e-14);
    EXPECT_NEAR(q[1], 1 + h, 1e-14);
    auto species = frame.span(kAtom_atomic_number);
    std::swap(species[0], species[1]);
    const auto reversed = hirshfeld_charge(frame, grid, beta);
    EXPECT_DOUBLE_EQ(reversed[0], q[1]);
    EXPECT_DOUBLE_EQ(reversed[1], q[0]);
}

TEST_F(Hirshfeld, HirshfeldChargePreservesFractionsInUnderflowTail) {
    beta[2] = 1;
    grid.oz = 40 * b;
    const auto q = hirshfeld_charge(frame, grid, beta);
    EXPECT_NEAR(q[0], 2. / 3, 1e-12);
    EXPECT_NEAR(q[1], 4. / 3, 1e-12);
}

TEST_F(Hirshfeld, HirshfeldChargeUsesHalfOpenZFastGridAndFrameUnits) {
    units::annotate(frame, "si");
    frame.span(kAtom_z)[1] = b * 1e-10;
    beta[2] = 1;
    grid = {1, 2, 2, 0, 0, 0, 2 * b, 2 * b, 2 * b, {0, 1, 0, 0}};
    const auto q = hirshfeld_charge(frame, grid, beta);
    const double h = 2 / (1 + 2 * std::exp(1.));
    EXPECT_NEAR(q[0] / units::elementary_charge_si, 1 - h, 1e-12);
    EXPECT_NEAR(q[1] / units::elementary_charge_si, h, 1e-12);
}

TEST_F(Hirshfeld, HirshfeldChargeRejectsInvalidGrid) {
    const auto valid = grid;
    for (double bad : {-1., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        grid = valid;
        grid.rho[0] = bad;
        EXPECT_THROW(hirshfeld_charge(frame, grid, beta),
                     std::invalid_argument);
        grid = valid;
        grid.ly = bad;
        EXPECT_THROW(hirshfeld_charge(frame, grid, beta),
                     std::invalid_argument);
    }
    grid = valid;
    grid.nx = 0;
    EXPECT_THROW(hirshfeld_charge(frame, grid, beta), std::invalid_argument);
    grid.nx = grid.ny = grid.nz = std::numeric_limits<int>::max();
    EXPECT_THROW(hirshfeld_charge(frame, grid, beta), std::invalid_argument);
    grid = valid;
    grid.rho.push_back(0.);
    EXPECT_THROW(hirshfeld_charge(frame, grid, beta), std::invalid_argument);
}

TEST_F(Hirshfeld, HirshfeldChargeRejectsInvalidAtoms) {
    EXPECT_THROW(hirshfeld_charge(frame, grid, std::span(beta, 2)),
                 std::invalid_argument);
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        beta[2] = bad;
        EXPECT_THROW(hirshfeld_charge(frame, grid, beta),
                     std::invalid_argument);
    }
    beta[2] = 2;
    frame.span(kAtom_x)[1] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(hirshfeld_charge(frame, grid, beta), std::invalid_argument);
    frame.span(kAtom_x)[1] = 0;
    frame.block("atoms").set_rows(1);
    EXPECT_THROW(hirshfeld_charge(frame, grid, beta), std::invalid_argument);
    frame.block("atoms").set_rows(2);
    frame.block("atoms").erase(kAtom_atomic_number.key);
    EXPECT_THROW(hirshfeld_charge(frame, grid, beta), std::invalid_argument);
}
} // namespace
