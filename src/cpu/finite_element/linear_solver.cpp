#include "atomiverse/cpu/finite_element/linear_solver.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/linalg/linear_solve.h"

extern "C" void dpbsv_(const char* uplo, const int* n, const int* kd,
                       const int* nrhs, double* ab, const int* ldab, double* b,
                       const int* ldb, int* info);

namespace ATV::cpu::fem {

ConjugateGradient::ConjugateGradient(double tol, int max_iter)
    : tol_(tol), max_iter_(max_iter) {
    if (!(tol > 0) || !std::isfinite(tol) || max_iter <= 0)
        throw std::invalid_argument(
            "ConjugateGradient needs a positive tolerance and iteration limit");
}

linalg::RealVector
ConjugateGradient::solve(const SparseMatrix& matrix,
                         const linalg::RealVector& load) const {
    linalg::RealVector diagonal = xt::zeros<double>({load.size()});
    for (int row = 0; row < matrix.size(); ++row)
        matrix.for_row(row, [&](int column, double value) {
            if (column == row)
                diagonal(row) = value;
        });
    return linalg::solve_pcg(
        [&](const linalg::RealVector& p) { return matrix.multiply(p); },
        diagonal, load, tol_, max_iter_);
}

linalg::RealVector BandCholesky::solve(const SparseMatrix& matrix,
                                       const linalg::RealVector& load) const {
    const int n = matrix.size();
    int band = 0;
    for (int row = 0; row < n; ++row)
        matrix.for_row(row, [&](int column, double) {
            band = std::max(band, row - column);
        });
    const int stride = band + 1, one = 1, leading = std::max(n, 1);
    std::vector<double> lower(static_cast<std::size_t>(stride) * n);
    for (int row = 0; row < n; ++row)
        matrix.for_row(row, [&](int column, double value) {
            if (column <= row)
                lower[static_cast<std::size_t>(column) * stride + row
                      - column] = value;
        });
    linalg::RealVector solution = load;
    int info = 0;
    dpbsv_("L", &n, &band, &one, lower.data(), &stride, solution.data(),
           &leading, &info);
    if (info != 0)
        throw std::runtime_error(
            "BandCholesky: the matrix is not positive definite (dpbsv info "
            + std::to_string(info) + ")");
    return solution;
}

} // namespace ATV::cpu::fem
