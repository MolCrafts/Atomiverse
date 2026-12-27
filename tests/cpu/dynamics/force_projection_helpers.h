#pragma once

#include "atomiverse/cpu/dynamics/fix_force_projection.h"
#include <gtest/gtest.h>
#include <limits>

namespace atv_test {
using namespace ATV;

template <class Fix>
void invalid_projection_arguments() {
    EXPECT_THROW(Fix(0, 0, 0), std::invalid_argument);
    EXPECT_THROW(Fix(1, std::numeric_limits<double>::quiet_NaN(), 0),
                 std::invalid_argument);
    EXPECT_THROW(Fix(1, 0, std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
    EXPECT_THROW(Fix(1, 0, 0, 0), std::invalid_argument);
    EXPECT_THROW(Fix(1, 0, 0, -1), std::invalid_argument);
}

template <class Fix>
void projection_types() {
    cpu::Context ctx;
    cpu::Frame f(1);
    Fix selected(1, 0, 0, 2);
    f.span(kAtom_type)[0] = 0;
    EXPECT_THROW(selected.build({ctx, f}), std::invalid_argument);
    f.block("atoms").erase(kAtom_type.key);
    EXPECT_THROW(selected.build({ctx, f}), std::invalid_argument);
    Fix all(1, 0, 0);
    EXPECT_NO_THROW(all.build({ctx, f}));
}

template <class Fix>
void project_current_rows(double expected_x, double expected_y) {
    cpu::Context ctx;
    cpu::Frame f(3);
    f.set_nlocal(2);
    f.set_nghost(1);
    auto types = f.span(kAtom_type);
    types[0] = types[2] = 1;
    types[1] = 2;
    Fix fix(1, 0, 0, 1);
    fix.build({ctx, f});
    for (int row = 0; row < 2; ++row) {
        for (int i = 0; i < 3; ++i) {
            f.span(kAtom_fx)[i] = 3;
            f.span(kAtom_fy)[i] = 4;
            f.span(kAtom_fz)[i] = 0;
        }
        fix.launch({ctx, f, 0, 0, false});
        EXPECT_EQ(f.span(kAtom_fx)[row], 3);
        EXPECT_EQ(f.span(kAtom_fy)[row], 4);
        fix.launch({ctx, f, 0, 0});
        for (int i = 0; i < 3; ++i) {
            EXPECT_EQ(f.span(kAtom_fx)[i], i == row ? expected_x : 3);
            EXPECT_EQ(f.span(kAtom_fy)[i], i == row ? expected_y : 4);
        }
        std::swap(types[0], types[1]);
    }
}

template <class Fix>
void project_initial_force(std::array<double, 3> expected) {
    cpu::Context ctx;
    cpu::Frame f(1);
    for (double scale : {1., -2., 1e307, 1e-300}) {
        Fix fix(2 * scale, -3 * scale, 5 * scale);
        f.span(kAtom_fx)[0] = 1;
        f.span(kAtom_fy)[0] = 3;
        f.span(kAtom_fz)[0] = 9;
        fix.initialize_forces({ctx, f, 0, 0});
        const auto check = [&] {
            EXPECT_NEAR(f.span(kAtom_fx)[0], expected[0], 1e-14);
            EXPECT_NEAR(f.span(kAtom_fy)[0], expected[1], 1e-14);
            EXPECT_NEAR(f.span(kAtom_fz)[0], expected[2], 1e-14);
        };
        check();
        fix.launch({ctx, f, 0, 0});
        check();
    }
}
} // namespace atv_test
