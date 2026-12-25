/// @file tests/cpu/finite_element/test_linear_solver.cpp
/// @brief Unit tests of the linear solvers (cpu/finite_element/linear_solver.h)
///        on the discrete Poisson matrix, whose solution is known.

#include <gtest/gtest.h>

#include <map>
#include <stdexcept>
#include <vector>

#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/finite_element/linear_solver.h"

using namespace ATV::cpu::fem;
using ATV::cpu::linalg::RealVector;

namespace {

constexpr int kSize = 9;

/// 2 on the diagonal and -1 between rows that are `stride` apart, which is
/// `stride` independent chains.
SparseMatrix chains(int stride) {
    std::vector<std::map<int, double>> rows(kSize);
    for (int i = 0; i < kSize; ++i) {
        rows[i][i] = 2;
        if (i >= stride)
            rows[i][i - stride] = rows[i - stride][i] = -1;
    }
    return SparseMatrix(rows);
}

/// Under a unit load, entry i of a chain of m is (i + 1) (m - i) / 2.
void expect_solves(const LinearSolver& solver) {
    for (const int stride : {1, 3}) {
        const RealVector u =
            solver.solve(chains(stride), xt::ones<double>({kSize}));
        const int m = kSize / stride;
        for (int row = 0; row < kSize; ++row) {
            const int i = row / stride;
            EXPECT_NEAR(u(row), (i + 1) * (m - i) / 2.0, 1e-10);
        }
    }
}

} // namespace

TEST(ConjugateGradient, ConstructorRejectsNonPositiveLimits) {
    EXPECT_THROW(ConjugateGradient(0, 10), std::invalid_argument);
    EXPECT_THROW(ConjugateGradient(1e-6, 0), std::invalid_argument);
}

TEST(ConjugateGradient, SolveMatchesPoissonSolution) {
    expect_solves(ConjugateGradient(1e-13, 100));
}

TEST(ConjugateGradient, SolveThrowsWithoutConvergence) {
    EXPECT_THROW(
        ConjugateGradient(1e-13, 1).solve(chains(1), xt::ones<double>({kSize})),
        std::runtime_error);
}

TEST(BandCholesky, SolveMatchesPoissonSolution) {
    expect_solves(BandCholesky{});
}

TEST(BandCholesky, SolveRejectsIndefiniteMatrix) {
    const SparseMatrix indefinite({{{0, 1.0}, {1, 2.0}}, {{0, 2.0}, {1, 1.0}}});
    EXPECT_THROW(BandCholesky{}.solve(indefinite, RealVector{1, 1}),
                 std::runtime_error);
}
