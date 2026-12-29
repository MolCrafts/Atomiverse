#include "atomiverse/cpu/finite_element/sparse_matrix.h"

#include <cstddef>

#include <xtensor/generators/xbuilder.hpp>

namespace ATV::cpu::fem
{

SparseMatrix::SparseMatrix(const std::vector<std::map<int, double>>& rows)
{
    start_.reserve(rows.size() + 1);
    start_.push_back(0);
    std::size_t entries = 0;
    for (const auto& row : rows)
    {
        entries += row.size();
        start_.push_back(static_cast<int>(entries));
    }
    column_.reserve(entries);
    value_.reserve(entries);
    for (const auto& row : rows)
    {
        for (const auto& [column, value] : row)
        {
            column_.push_back(column);
            value_.push_back(value);
        }
    }
}

linalg::RealVector SparseMatrix::multiply(const linalg::RealVector& x) const
{
    linalg::RealVector y = xt::zeros<double>({x.size()});
    for (int row = 0; row < size(); ++row)
        for_row(row, [&](int column, double value) { y(row) += value * x(column); });
    return y;
}

} // namespace ATV::cpu::fem
