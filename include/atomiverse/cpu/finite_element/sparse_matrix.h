/// @file cpu/finite_element/sparse_matrix.h
/// @brief The assembled matrix, stored by compressed rows.
#pragma once

#include <map>
#include <vector>

#include "atomiverse/cpu/linalg/matrix.h"

namespace ATV::cpu
{
class Frame;
}

namespace ATV::cpu::fem
{

namespace internal
{
class ReducedEquations;
}

class Element;
class WeakForm;

/// @brief Symmetric sparse matrix; both triangles are stored.
class SparseMatrix
{
  public:
    /// @param rows Column → value of the stored entries of each row.
    explicit SparseMatrix(const std::vector<std::map<int, double>>& rows);

    /// @return Number of rows.
    [[nodiscard]] int size() const { return static_cast<int>(start_.size()) - 1; }

    /// @brief Call `visit(column, value)` for each stored entry of a row, by
    ///        ascending column.
    /// @param row   Row index.
    /// @param visit The callable.
    template <typename Visit>
    void for_row(int row, Visit&& visit) const
    {
        for (int i = start_[row]; i < start_[row + 1]; ++i)
            visit(column_[i], value_[i]);
    }

    /// @param x Vector of `size()` entries.
    /// @return The product with x.
    [[nodiscard]] linalg::RealVector multiply(const linalg::RealVector& x) const;

  private:
    friend class internal::ReducedEquations;
    friend SparseMatrix stiffness(const Frame& frame, const Element& element, const WeakForm& form);

    std::vector<int> start_, column_;
    std::vector<double> value_;
};

} // namespace ATV::cpu::fem
