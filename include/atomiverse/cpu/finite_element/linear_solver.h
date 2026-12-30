/// @file cpu/finite_element/linear_solver.h
/// @brief How K u = f is solved.
#pragma once

#include "atomiverse/cpu/finite_element/sparse_matrix.h"
#include "atomiverse/cpu/linalg/matrix.h"

namespace ATV::cpu::fem
{

/// @brief Solves K u = f for a symmetric positive-definite K. It knows nothing
///        of elements or weak forms.
class LinearSolver
{
  public:
    virtual ~LinearSolver() = default;

    /// @param matrix K.
    /// @param load   f.
    /// @return u.
    /// @throws std::exception if the system cannot be solved.
    [[nodiscard]] virtual linalg::RealVector solve(const SparseMatrix& matrix,
                                                   const linalg::RealVector& load) const = 0;
};

/// @brief Jacobi-preconditioned conjugate gradient. Memory grows with the
///        number of stored entries only.
class ConjugateGradient final : public LinearSolver
{
  public:
    /// @param tol      Residual norm relative to the load, positive.
    /// @param max_iter Iterations allowed, positive.
    /// @throws std::invalid_argument outside those ranges.
    ConjugateGradient(double tol, int max_iter);

    [[nodiscard]] linalg::RealVector solve(const SparseMatrix& matrix, const linalg::RealVector& load) const override;

  private:
    double tol_;
    int max_iter_;
};

/// @brief Direct band Cholesky factorization (LAPACK dpbsv). Memory grows with
///        the bandwidth, so number the nodes along the longest side.
class BandCholesky final : public LinearSolver
{
  public:
    [[nodiscard]] linalg::RealVector solve(const SparseMatrix& matrix, const linalg::RealVector& load) const override;
};

/// @brief Sparse direct Cholesky in unit lower triangular and diagonal form.
///        Reorders the free equations to limit fill before each factorization.
class SparseCholesky final : public LinearSolver
{
  public:
    /// @brief Solve a symmetric positive-definite system without pivoting.
    /// @param matrix Reduced stiffness, in load per unit unknown.
    /// @param load Reduced nodal forces [N] or heat flows [W].
    /// @return Displacements [m] or temperatures [K] in the input equation order.
    /// @throws std::invalid_argument For inconsistent dimensions, invalid indices or nonfinite data.
    /// @throws std::runtime_error For a nonpositive or numerically singular pivot or a nonfinite solution.
    [[nodiscard]] linalg::RealVector solve(const SparseMatrix& matrix, const linalg::RealVector& load) const override;
};

} // namespace ATV::cpu::fem
