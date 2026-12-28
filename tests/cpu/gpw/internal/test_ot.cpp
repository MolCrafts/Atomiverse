/// @file tests/cpu/gpw/internal/test_ot.cpp
/// @brief Unit tests of the orbital-transformation kernels
///        (cpu/gpw/internal/ot.h).

#include <gtest/gtest.h>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/gpw/internal/ot.h"

using ATV::cpu::gpw::internal::occupied_eigenvectors;
using ATV::cpu::linalg::RealMatrix;

TEST(OccupiedEigenvectors, SpanLowestOrthonormalSolutionsOfHcEqualsSce) {
    const RealMatrix h = {
        {-1.0, 0.3, 0.1}, {0.3, 0.5, -0.2}, {0.1, -0.2, -0.4}};
    const RealMatrix s = {{1.0, 0.2, 0.0}, {0.2, 1.0, 0.1}, {0.0, 0.1, 1.0}};
    const RealMatrix c = occupied_eigenvectors(h, s, 2);
    ASSERT_EQ(c.shape(0), 3u);
    ASSERT_EQ(c.shape(1), 2u);
    const RealMatrix sc = xt::linalg::dot(s, c);
    const RealMatrix hc = xt::linalg::dot(h, c);
    const RealMatrix overlap = xt::linalg::dot(xt::transpose(c), sc);
    const RealMatrix eps = xt::linalg::dot(xt::transpose(c), hc);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            EXPECT_NEAR(overlap(i, j), i == j ? 1.0 : 0.0, 1e-12);
    // Stationary: H C lies in the span of S C.
    const RealMatrix residual = hc - RealMatrix(xt::linalg::dot(sc, eps));
    for (const double r : residual)
        EXPECT_NEAR(r, 0.0, 1e-12);
    // The third solution lies above: tr(S^-1 H) is the sum of all three.
    const RealMatrix all = occupied_eigenvectors(h, s, 3);
    const RealMatrix e3 = xt::linalg::dot(xt::transpose(all),
                                          RealMatrix(xt::linalg::dot(h, all)));
    EXPECT_LT(eps(0, 0), eps(1, 1));
    EXPECT_LT(eps(1, 1), e3(2, 2));
}
