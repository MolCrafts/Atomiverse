/// @file cpu/finite_element/linear_solver.h
/// @brief How K u = f is solved.
#pragma once

#include "atomiverse/cpu/finite_element/sparse_matrix.h"
#include "atomiverse/cpu/linalg/matrix.h"

namespace ATV::cpu::fem {

/// @brief Solves K u = f for a symmetric positive-definite K. It knows nothing
///        of elements or weak forms.
class LinearSolver {
  public:
    virtual ~LinearSolver() = default;

    /// @param matrix K.
    /// @param load   f.
    /// @return u.
    /// @throws std::exception if the system cannot be solved.
    virtual linalg::RealVector solve(const SparseMatrix& matrix,
                                     const linalg::RealVector& load) const = 0;
};

/// @brief Jacobi-preconditioned conjugate gradient. Memory grows with the
///        number of stored entries only.
class ConjugateGradient final : public LinearSolver {
  public:
    /// @param tol      Residual norm relative to the load, positive.
    /// @param max_iter Iterations allowed, positive.
    /// @throws std::invalid_argument outside those ranges.
    ConjugateGradient(double tol, int max_iter);

    linalg::RealVector solve(const SparseMatrix& matrix,
                             const linalg::RealVector& load) const override;

  private:
    double tol_;
    int max_iter_;
};

/// @brief Direct band Cholesky factorization (LAPACK dpbsv). Memory grows with
///        the bandwidth, so number the nodes along the longest side.
class BandCholesky final : public LinearSolver {
  public:
    linalg::RealVector solve(const SparseMatrix& matrix,
                             const linalg::RealVector& load) const override;
};

} // namespace ATV::cpu::fem
