/// @file tests/cpu/scf/internal/test_eigen_solver.cpp
/// @brief Unit tests of `cpu::scf::internal::EigenSolver`
///        (cpu/scf/internal/eigen_solver.h): the generalized eigensolve of
///        `step()` on a known 2×2 answer.

#include <gtest/gtest.h>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/eigen_solver.h"

using namespace ATV;
using cpu::scf::RealMatrix;
using cpu::scf::internal::EigenSolver;

TEST(EigenSolver, StepSolvesStandardEigenproblemForIdentityOverlap) {
    // F = diag(2, 1), S = I ⇒ the generalized eigenproblem F C = S C ε reduces
    // to the standard one; eigenvalues are returned ascending {1, 2}.
    RealMatrix F = xt::eye<double>(2);
    F(0, 0) = 2.0;
    F(1, 1) = 1.0;
    RealMatrix S = xt::eye<double>(2);
    EigenSolver es;
    auto [eig, C] = es.step(F, S);
    EXPECT_NEAR(eig(0), 1.0, 1e-12);
    EXPECT_NEAR(eig(1), 2.0, 1e-12);
    EXPECT_EQ(C.shape()[0], 2u);
    EXPECT_EQ(C.shape()[1], 2u);
}
