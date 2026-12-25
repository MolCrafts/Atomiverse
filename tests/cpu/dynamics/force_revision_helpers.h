#pragma once

#include <gtest/gtest.h>

namespace atv_test {
template <class Fix>
void check_force_revision(Fix& fix, double& x, double& y, double& z) {
    auto previous = fix.force_revision();
    auto changed = [&] {
        const auto current = fix.force_revision();
        EXPECT_NE(previous, current);
        EXPECT_EQ(current, fix.force_revision());
        previous = current;
    };
    // Each pair of sign flips used to cancel in the CUDA epoch hash.
    x = -x;
    y = -y;
    changed();
    x = -x;
    z = -z;
    changed();
    y = -y;
    z = -z;
    changed();
    x = 0.;
    changed();
    x = -0.;
    changed();
    y += 1;
    changed();
    z += 1;
    changed();
}
} // namespace atv_test
