/// @file tests/cpu/finite_element/test_sparse_matrix.cpp
/// @brief Unit tests of cpu/finite_element/sparse_matrix.h.

#include <gtest/gtest.h>

#include <utility>
#include <vector>

#include "atomiverse/cpu/finite_element/sparse_matrix.h"

using ATV::cpu::fem::SparseMatrix;
using ATV::cpu::linalg::RealVector;

namespace {
/// The middle row is empty.
SparseMatrix matrix() {
    return SparseMatrix({{{2, 5.0}, {0, 1.0}}, {}, {{0, 5.0}}});
}
} // namespace

TEST(SparseMatrix, ForRowVisitsStoredEntriesByColumn) {
    std::vector<std::vector<std::pair<int, double>>> rows(3);
    ASSERT_EQ(matrix().size(), 3);
    for (int row = 0; row < 3; ++row)
        matrix().for_row(row, [&](int column, double value) {
            rows[row].emplace_back(column, value);
        });
    using Row = std::vector<std::pair<int, double>>;
    EXPECT_EQ(rows[0], (Row{{0, 1.0}, {2, 5.0}}));
    EXPECT_EQ(rows[1], Row{});
    EXPECT_EQ(rows[2], (Row{{0, 5.0}}));
}

TEST(SparseMatrix, MultiplyMatchesDenseProduct) {
    const RealVector y = matrix().multiply(RealVector{2, 3, 7});
    EXPECT_EQ(y(0), 37);
    EXPECT_EQ(y(1), 0);
    EXPECT_EQ(y(2), 10);
}
