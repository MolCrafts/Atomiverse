#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

namespace atv_test::potentials {

template <class Angle>
void expect_invalid_angle_tables() {
    EXPECT_THROW(Angle({}, {}), std::invalid_argument);
    EXPECT_THROW(Angle({1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(Angle({NAN}, {1}), std::invalid_argument);
    EXPECT_THROW(Angle({1}, {INFINITY}), std::invalid_argument);
}

} // namespace atv_test::potentials
