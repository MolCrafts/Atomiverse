#include "atomiverse/cpu/finite_element/sparse_matrix.h"

#include <xtensor/generators/xbuilder.hpp>

namespace ATV::cpu::fem {

SparseMatrix::SparseMatrix(const std::vector<std::map<int, double>>& rows)
    : start_{0} {
    for (const auto& row : rows) {
        for (const auto& [column, value] : row) {
            column_.push_back(column);
            value_.push_back(value);
        }
        start_.push_back(static_cast<int>(column_.size()));
    }
}

linalg::RealVector SparseMatrix::multiply(const linalg::RealVector& x) const {
    linalg::RealVector y = xt::zeros<double>({x.size()});
    for (int row = 0; row < size(); ++row)
        for_row(row,
                [&](int column, double value) { y(row) += value * x(column); });
    return y;
}

} // namespace ATV::cpu::fem
