#pragma once

#include <array>
#include <utility>

#include <gtest/gtest.h>

namespace atv_test
{
/// @brief Every edit of the vector a fix applies gives a new force revision.
/// @param fix Fix under test.
/// @param v Its present vector.
/// @param set `set(fix, x, y, z)` stores a vector.
template <class Fix, class Set>
void check_force_revision(Fix& fix, std::array<double, 3> v, Set set)
{
    // Assign fresh fixes after the first observation at each address.
    Fix copy_target = fix;
    Fix move_target = fix;
    const auto copy_before = copy_target.force_revision();
    const auto move_before = move_target.force_revision();
    set(fix, -v[0], v[1], v[2]);
    copy_target = fix;
    EXPECT_NE(copy_before, copy_target.force_revision());
    Fix replacement = fix;
    move_target = std::move(replacement);
    EXPECT_NE(move_before, move_target.force_revision());
    set(fix, v[0], v[1], v[2]);

    auto previous = fix.force_revision();
    auto check = [&](double x, double y, double z) {
        set(fix, x, y, z);
        const auto current = fix.force_revision();
        EXPECT_NE(previous, current);
        EXPECT_EQ(current, fix.force_revision());
        previous = current;
    };
    // A revision built from a sum or product of the components misses a pair
    // of sign flips.
    check(-v[0], -v[1], v[2]);
    check(v[0], -v[1], -v[2]);
    check(v[0], v[1], v[2]);
    check(0., v[1], v[2]);
    check(-0., v[1], v[2]);
    check(-0., v[1] + 1, v[2]);
    check(-0., v[1] + 1, v[2] + 1);
}
} // namespace atv_test
