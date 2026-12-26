#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/observe/hirshfeld.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/observe/hirshfeld.cuh"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace {
using namespace ATV;
constexpr double b = units::kBohrInAngstrom;
constexpr double beta[] = {0, 1, 2};

TEST(Hirshfeld, HirshfeldChargeMatchesCpuAcrossPointBatches) {
    cpu::Frame frame(3);
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1 + i % 2;
        frame.span(kAtom_x)[i] = (i - 1) * b;
        frame.span(kAtom_y)[i] = i * b / 3;
        frame.span(kAtom_z)[i] = -i * b / 2;
    }
    for (int count : {65535, 65536, 65537, 131073}) {
        SCOPED_TRACE(count);
        cpu::DensityGrid grid{1, 1, count, 0, 0, -2 * b, b, b, 4 * b, {}};
        if (count == 65536)
            grid = {32, 32, 64, 0, 0, -2 * b, b, b, 4 * b, {}};
        for (int i = 0; i < count; ++i)
            grid.rho.push_back((i % 13) / 10.);
        grid.rho.back() = count / 4.;
        const auto ref = cpu::hirshfeld_charge(frame, grid, beta);
        const auto q = ATV::cuda::hirshfeld_charge(frame, grid, beta);
        ASSERT_EQ(q.size(), ref.size());
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(
                q[i], ref[i],
                1e-9 * std::abs(frame.span(kAtom_atomic_number)[i] - ref[i]));
        EXPECT_EQ(q, ATV::cuda::hirshfeld_charge(frame, grid, beta));
    }
}

TEST(Hirshfeld, HirshfeldChargePreservesTailAcrossAtomTilesInFrameUnits) {
    cpu::Frame frame(129);
    units::annotate(frame, "si");
    for (int i = 0; i < 129; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = i * b * 1e-12;
    }
    cpu::DensityGrid grid{1, 1, 1, 0, 0, 40 * b, b, b, b, {129}};
    const auto ref = cpu::hirshfeld_charge(frame, grid, beta);
    const auto q = ATV::cuda::hirshfeld_charge(frame, grid, beta);
    ASSERT_EQ(q.size(), ref.size());
    for (int i = 0; i < 129; ++i)
        EXPECT_NEAR(q[i], ref[i],
                    1e-9 * std::abs(units::elementary_charge_si - ref[i]));
}

TEST(Hirshfeld, HirshfeldChargeCombinesUnequalPeaksAcrossPartialTiles) {
    for (int n : {31, 32, 33, 99, 1025}) {
        SCOPED_TRACE(n);
        cpu::Frame frame(n);
        for (int i = 0; i < n; ++i) {
            frame.span(kAtom_atomic_number)[i] = i == n - 1 ? 2 : 1;
            frame.span(kAtom_x)[i] = (1 - double(i) / n) * b;
        }
        cpu::DensityGrid grid{1,  1, 131, 0,     0,
                              -b, b, b,   2 * b, std::vector<double>(131, 1.)};
        grid.rho[0] = 0;
        const auto ref = cpu::hirshfeld_charge(frame, grid, beta);
        const auto q = ATV::cuda::hirshfeld_charge(frame, grid, beta);
        ASSERT_EQ(q.size(), ref.size());
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(
                q[i], ref[i],
                1e-9 * std::abs(frame.span(kAtom_atomic_number)[i] - ref[i]));
    }
}

TEST(Hirshfeld, HirshfeldChargeRejectsInvalidSamplesInAnyBatch) {
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    cpu::DensityGrid grid{1, 1, 65537, 0, 0,
                          0, b, b,     b, std::vector<double>(65537)};
    for (int i : {0, 65536}) {
        for (double bad : {-1., std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN()}) {
            grid.rho[i] = bad;
            EXPECT_THROW(ATV::cuda::hirshfeld_charge(frame, grid, beta),
                         std::invalid_argument);
        }
        grid.rho[i] = 0;
    }
}
} // namespace
