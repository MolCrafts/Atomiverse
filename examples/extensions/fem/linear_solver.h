/// @file linear_solver.h
/// @brief How K u = f is solved: a sparse matrix and linear solvers.
#pragma once

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/cpu/linalg/linear_solve.h"

namespace fem_example {

using Vector = ATV::cpu::linalg::RealVector;

/// @brief Symmetric sparse matrix, both triangles stored by compressed rows.
class SparseMatrix {
  public:
    explicit SparseMatrix(const std::vector<std::map<int, double>>& rows)
        : start_{0} {
        for (const auto& row : rows) {
            for (const auto& [column, value] : row) {
                column_.push_back(column);
                value_.push_back(value);
            }
            start_.push_back(static_cast<int>(column_.size()));
        }
    }

    int size() const { return static_cast<int>(start_.size()) - 1; }

    /// @brief Call `visit(column, value)` for each stored entry of a row.
    template <typename Visit>
    void for_row(int row, Visit&& visit) const {
        for (int i = start_[row]; i < start_[row + 1]; ++i)
            visit(column_[i], value_[i]);
    }

    Vector operator*(const Vector& x) const {
        Vector y = xt::zeros<double>({x.size()});
        for (int row = 0; row < size(); ++row)
            for_row(row, [&](int column, double value) {
                y(row) += value * x(column);
            });
        return y;
    }

  private:
    std::vector<int> start_, column_;
    std::vector<double> value_;
};

/// @brief Solves K u = f for a symmetric positive-definite K. It knows
///        nothing of elements or weak forms.
class LinearSolver {
  public:
    virtual ~LinearSolver() = default;

    /// @throws std::runtime_error if K cannot be solved.
    virtual Vector solve(const SparseMatrix& matrix,
                         const Vector& load) const = 0;
};

/// @brief Jacobi-preconditioned conjugate gradient.
class ConjugateGradient final : public LinearSolver {
  public:
    /// @param tol      Residual norm relative to the right-hand side.
    /// @param max_iter Iterations allowed.
    ConjugateGradient(double tol, int max_iter)
        : tol_(tol), max_iter_(max_iter) {}

    Vector solve(const SparseMatrix& matrix,
                 const Vector& load) const override {
        Vector diagonal = xt::zeros<double>({load.size()});
        for (int row = 0; row < matrix.size(); ++row)
            matrix.for_row(row, [&](int column, double value) {
                if (column == row)
                    diagonal(row) = value;
            });
        return ATV::cpu::linalg::solve_pcg(
            [&](const Vector& p) { return matrix * p; }, diagonal, load, tol_,
            max_iter_);
    }

  private:
    double tol_;
    int max_iter_;
};

extern "C" void dpbsv_(const char* uplo, const int* n, const int* kd,
                       const int* nrhs, double* ab, const int* ldab, double* b,
                       const int* ldb, int* info);

/// @brief Direct band Cholesky factorization (LAPACK dpbsv). Memory grows
///        with the bandwidth, so number the nodes along the longest side.
class BandCholesky final : public LinearSolver {
  public:
    Vector solve(const SparseMatrix& matrix,
                 const Vector& load) const override {
        const int n = matrix.size();
        int band = 0;
        for (int row = 0; row < n; ++row)
            matrix.for_row(row, [&](int column, double) {
                band = std::max(band, row - column);
            });
        const int stride = band + 1, one = 1;
        std::vector<double> lower(static_cast<std::size_t>(stride) * n);
        for (int row = 0; row < n; ++row)
            matrix.for_row(row, [&](int column, double value) {
                if (column <= row)
                    lower[static_cast<std::size_t>(column) * stride + row
                          - column] = value;
            });
        Vector solution = load;
        int info = 0;
        dpbsv_("L", &n, &band, &one, lower.data(), &stride, solution.data(), &n,
               &info);
        if (info != 0)
            throw std::runtime_error(
                "BandCholesky: the matrix is not positive definite (dpbsv info "
                + std::to_string(info) + ")");
        return solution;
    }
};

} // namespace fem_example
