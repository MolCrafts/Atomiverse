#pragma once

#include <utility>

#include <gtest/gtest.h>

namespace atv_test {
template <class Fix>
void check_force_revision(Fix& fix, double& x, double& y, double& z) {
    // Assign fresh fixes after the first observation at each address.
    Fix copy_target = fix;
    Fix move_target = fix;
    const auto copy_before = copy_target.force_revision();
    const auto move_before = move_target.force_revision();
    x = -x;
    copy_target = fix;
    EXPECT_NE(copy_before, copy_target.force_revision());
    Fix replacement = fix;
    move_target = std::move(replacement);
    EXPECT_NE(move_before, move_target.force_revision());
    x = -x;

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
