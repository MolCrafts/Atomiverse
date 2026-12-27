/// @file tests/cpu/observe/test_electrode_charge.cpp
/// @brief Unit tests of `cpu::ElectrodeChargeObserver`
///        (cpu/observe/electrode_charge.h): kAtom_charge summed by electrode
///        type.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/electrode_charge.h"

using namespace ATV;
using cpu::ElectrodeChargeObserver;

namespace {

/// Parallel-plate toy: 4 left (type 1, q=+0.125), 4 right (type 2, q=-0.125),
/// 2 electrolyte (type 3, q=1) that must not enter electrode totals.
cpu::Frame parallel_plate_toy() {
    cpu::Frame f(10);
    auto x = f.span(kAtom_x);
    auto y = f.span(kAtom_y);
    auto z = f.span(kAtom_z);
    auto type = f.span(kAtom_type);
    auto q = f.span(kAtom_charge);
    auto mass = f.span(kAtom_mass);
    auto tag = f.span(kAtom_tag);

    const double left_x[4] = {2, 6, 10, 14};
    for (int i = 0; i < 4; ++i) {
        x[i] = left_x[i];
        y[i] = 2.0;
        z[i] = 1.0;
        type[i] = 1;
        q[i] = 0.125;
        mass[i] = 12.0;
        tag[i] = i + 1;
    }
    for (int i = 0; i < 4; ++i) {
        const int j = 4 + i;
        x[j] = left_x[i];
        y[j] = 2.0;
        z[j] = 9.0;
        type[j] = 2;
        q[j] = -0.125;
        mass[j] = 12.0;
        tag[j] = j + 1;
    }
    x[8] = 5.0;
    y[8] = 5.0;
    z[8] = 5.0;
    type[8] = 3;
    q[8] = 1.0;
    mass[8] = 23.0;
    tag[8] = 9;
    x[9] = 15.0;
    y[9] = 5.0;
    z[9] = 5.0;
    type[9] = 3;
    q[9] = 1.0;
    mass[9] = 23.0;
    tag[9] = 10;

    f.box = cpu::Box::cubic(20.0);
    return f;
}

} // namespace

// The electrolyte (type 3, q = +1 each) is not an electrode: the totals
// are the walls' own ±0.5.
TEST(ElectrodeChargeObserver, LaunchSumsChargePerElectrodeType) {
    auto frame = parallel_plate_toy();
    ElectrodeChargeObserver obs({1, 2});

    cpu::Context ctx;
    cpu::LaunchContext lc{ctx, frame, 0, 0};
    obs.launch(lc);

    std::vector<int> reversed(100);
    std::iota(reversed.rbegin(), reversed.rend(), 2);
    ElectrodeChargeObserver large(reversed);
    large.launch(lc);
    EXPECT_EQ(large.total_charge(99), -0.5);
    EXPECT_EQ(large.total_charge(98), 2.);
    EXPECT_EQ(large.total_charge(0), 0.);
    obs.launch(lc);
    EXPECT_EQ(obs.n_electrodes(), 2u);
    EXPECT_NEAR(obs.total_charge(0), 0.5, 1e-12);
    EXPECT_NEAR(obs.total_charge(1), -0.5, 1e-12);

    ASSERT_TRUE(frame.meta.contains(kElectrodeCharge.key));
    const auto& pack = frame.meta.get(kElectrodeCharge);
    EXPECT_NEAR(pack[0], 0.5, 1e-12);
    EXPECT_NEAR(pack[1], -0.5, 1e-12);
    EXPECT_NEAR(pack[2], 0.0, 1e-15);

    frame.span(kAtom_type)[0] = 9;
    frame.span(kAtom_type)[4] = 7;
    ElectrodeChargeObserver many({2, 11, 1, 9, 7});
    many.launch(lc);
    EXPECT_EQ(many.total_charges(),
              (std::vector<double>{-0.375, 0, 0.375, 0.125, -0.125}));
    EXPECT_EQ(pack, (MetaF64x3{-0.375, 0, 0.375}));
    frame.span(kAtom_charge)[0] = 0.75;
    many.launch(lc);
    EXPECT_EQ(many.total_charges(),
              (std::vector<double>{-0.375, 0, 0.375, 0.75, -0.125}));
}

TEST(ElectrodeChargeObserver, ConstructorRejectsEmptyTypes) {
    EXPECT_THROW(ElectrodeChargeObserver({1, 1}), std::invalid_argument);
    EXPECT_THROW(ElectrodeChargeObserver({1}, -1), std::invalid_argument);
    EXPECT_THROW(ElectrodeChargeObserver(std::vector<int>{}),
                 std::invalid_argument);
}

TEST(ElectrodeChargeObserver, LaunchRetainsOnlyOrderedCadenceRows) {
    auto frame = parallel_plate_toy();
    cpu::Context ctx;
    ElectrodeChargeObserver obs({3, 2, 7, 1}, 2);
    obs.prepare(3, false);
    obs.launch({ctx, frame, 0, 0});
    frame.span(kAtom_charge)[0] = 0.625;
    obs.launch({ctx, frame, 0, 1});
    EXPECT_EQ(obs.total_charge(3), 1.);
    obs.launch({ctx, frame, 0, 2});
    EXPECT_EQ(obs.sample_steps(), (std::vector<BigInt>{0, 2}));
    EXPECT_EQ(obs.sample_charges(),
              (std::vector<double>{2, -.5, 0, .5, 2, -.5, 0, 1}));
}

TEST(ElectrodeChargeObserver, PrepareRejectsOversizedHistory) {
    ElectrodeChargeObserver obs({1, 2}, 1);
    EXPECT_THROW(obs.prepare(std::numeric_limits<BigInt>::max(), false),
                 std::length_error);
}

TEST(ElectrodeChargeObserver, LaunchRejectsUnreservedSample) {
    auto frame = parallel_plate_toy();
    cpu::Context ctx;
    ElectrodeChargeObserver obs({1}, 1);
    EXPECT_THROW(obs.launch({ctx, frame, 0, 0}), std::length_error);
}
