/// @file tests/mpi/world_size.h
/// @brief The world-size assertion of a rank-tagged MPI test.
///
/// A test named `*On<Count>[Or<Count>...]Rank(s)` (`OnOneRank`,
/// `OnTwoOrFourRanks`) is registered at those world sizes only
/// (tests/CMakeLists.txt, `atv_unit_test(... RANKS ...)`). It opens with
/// `ASSERT_TRUE(atv_test::world_size_is({...}))`, so a launch at any other
/// size fails instead of passing vacuously.
#pragma once

#include <gtest/gtest.h>
#include <mpi.h>

#include <initializer_list>

namespace atv_test {

inline ::testing::AssertionResult
world_size_is(std::initializer_list<int> sizes) {
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    for (const int s : sizes)
        if (s == size)
            return ::testing::AssertionSuccess();
    ::testing::AssertionResult failure = ::testing::AssertionFailure();
    failure << "launched on " << size << " ranks; registered for";
    for (const int s : sizes)
        failure << ' ' << s;
    return failure;
}

} // namespace atv_test
