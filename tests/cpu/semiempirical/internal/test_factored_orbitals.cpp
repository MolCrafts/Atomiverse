#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"
#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

using ATV::cpu::linalg::RealMatrix;
using ATV::cpu::semiempirical::internal::FactoredOrbitals;

TEST(FactoredOrbitals, BacktransformRecoversOccupiedGeneralizedEigenpairs)
{
    RealMatrix s = {{1., .2, -.1}, {.2, 1., .35}, {-.1, .35, 1.}};
    RealMatrix h = {{-.9, .1, .05}, {.1, -.36, .2}, {.05, .2, .15}};
    FactoredOrbitals solver(3);
    ATV::cpu::linalg::RealVector eps = {0., 0., 0.};
    for (double shift : {-.12, .23})
    {
        s(0, 1) = s(1, 0) = shift;
        solver.factor(s);
        h(1, 1) += shift;
        auto c = h;
        const auto* storage = c.data();
        solver.diagonalize(c, eps, [](const auto& spectrum) {
            EXPECT_EQ(spectrum.size(), 3u);
            EXPECT_LT(spectrum[1], spectrum[2]);
            return 2;
        });
        solver.backtransform(c, 2);
        EXPECT_EQ(storage, c.data());
        for (int k = 0; k < 2; ++k)
        {
            double norm[2] = {};
            for (int i = 0; i < 3; ++i)
            {
                double hc = 0;
                double sc = 0;
                for (int j = 0; j < 3; ++j)
                {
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

TEST(FactoredOrbitals, FactorRejectsIndefiniteOverlap)
{
    RealMatrix s = {{1., 2.}, {2., 1.}};
    FactoredOrbitals solver(2);
    EXPECT_THROW(solver.factor(s), std::runtime_error);
}

TEST(FactoredOrbitals, BacktransformSolvesBandedFactorAcrossPartialPanels)
{
    constexpr int n = 523;
    RealMatrix s = xt::zeros<double>({n, n});
    RealMatrix h = xt::zeros<double>({n, n});
    FactoredOrbitals solver(n);
    ATV::cpu::linalg::RealVector eps = xt::zeros<double>({n});
    // S = L L^T with unit diagonal and one nonzero subdiagonal in L.
    for (int stride : {17, 1})
    {
        s.fill(0.);
        for (int i = 0; i < n; ++i)
        {
            s(i, i) = i < stride ? 1. : 1.0625;
            if (i >= stride)
                s(i, i - stride) = s(i - stride, i) = .25;
            h(i, i) = i + 1;
        }
        solver.factor(s);
        auto c = h;
        solver.diagonalize(c, eps);
        const auto u = c;
        solver.backtransform(c, 7);
        for (int j = 0; j < 7; ++j)
        {
            for (int i = 0; i < n; ++i)
                EXPECT_NEAR(c(i, j) + (i + stride < n ? .25 * c(i + stride, j) : 0.), u(i, j), 1e-13);
        }
        EXPECT_EQ(c(0, 7), u(0, 7));
    }
}

TEST(FactoredOrbitals, DiagonalizeRecoversSpectrumAcrossBandedPanels)
{
    constexpr int n = 397;
    constexpr int stride = 19;
    RealMatrix s = xt::zeros<double>({n, n});
    RealMatrix h = xt::zeros<double>({n, n});
    // S = L L^T and H = L diag(1,...,n) L^T, L = I + 1/4 on subdiagonal 19.
    for (int i = 0; i < n; ++i)
    {
        s(i, i) = 1.;
        h(i, i) = i + 1;
        if (i >= stride)
        {
            const int j = i - stride;
            s(i, i) += .0625;
            h(i, i) += .0625 * (j + 1);
            s(i, j) = s(j, i) = .25;
            h(i, j) = h(j, i) = .25 * (j + 1);
        }
    }
    FactoredOrbitals solver(n);
    ATV::cpu::linalg::RealVector eps = xt::zeros<double>({n});
    solver.factor(s);
    solver.diagonalize(h, eps);
    for (int i = 0; i < n; ++i)
        EXPECT_NEAR(eps(i), i + 1, 1e-12);
}
