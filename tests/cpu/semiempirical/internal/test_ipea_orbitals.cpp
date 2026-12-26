#include "atomiverse/cpu/semiempirical/internal/ipea_orbitals.h"
#include <gtest/gtest.h>

using ATV::cpu::linalg::RealMatrix;
using ATV::cpu::semiempirical::internal::IpeaOrbitals;

TEST(IpeaOrbitals, BacktransformRecoversOccupiedGeneralizedEigenpairs) {
    RealMatrix s = {{1., .2, -.1}, {.2, 1., .35}, {-.1, .35, 1.}};
    RealMatrix h = {{-.9, .1, .05}, {.1, -.36, .2}, {.05, .2, .15}};
    IpeaOrbitals solver(3);
    const auto* storage = solver.coefficients().data();
    for (double shift : {-.12, .23}) {
        s(0, 1) = s(1, 0) = shift;
        solver.factor(s);
        h(1, 1) += shift;
        solver.diagonalize(h);
        const auto& eps = solver.eigenvalues();
        solver.backtransform(2);
        const auto& c = solver.coefficients();
        EXPECT_EQ(storage, c.data());
        for (int k = 0; k < 2; ++k) {
            double norm[2] = {};
            for (int i = 0; i < 3; ++i) {
                double hc = 0, sc = 0;
                for (int j = 0; j < 3; ++j) {
                    hc += h(i, j) * c(j, k);
                    sc += s(i, j) * c(j, k);
                }
                EXPECT_NEAR(hc, eps(k) * sc, 1e-12);
                for (int j = 0; j < 2; ++j)
                    norm[j] += c(i, j) * sc;
            }
            for (int j = 0; j < 2; ++j)
                EXPECT_NEAR(norm[j], j == k ? 1. : 0., 1e-12);
        }
    }
}

TEST(IpeaOrbitals, FactorRejectsIndefiniteOverlap) {
    RealMatrix s = {{1., 2.}, {2., 1.}};
    IpeaOrbitals solver(2);
    EXPECT_THROW(solver.factor(s), std::runtime_error);
}
