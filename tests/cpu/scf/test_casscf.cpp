/// @file tests/cpu/scf/test_casscf.cpp
/// @brief Generalized Fock elements used by the orbital step.
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/casscf_fock.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"

#include <cmath>
#include <gtest/gtest.h>

namespace {
using namespace ATV::cpu::scf;

TEST(CasscfIntegrals, TransformMatchesFullRotationWithRectangularCoefficients) {
    auto g = xt::xtensor<double, 4>::from_shape({5, 5, 5, 5});
    auto C = xt::xtensor<double, 2>::from_shape({5, 4});
    xt::xtensor<double, 2> h = xt::eye<double>(5);
    for (std::size_t i = 0; i < g.size(); ++i)
        g.data()[i] = i < 25 ? 0.0 : std::cos(i + 0.3);
    internal::CasscfIntegrals mo(g, 4, 2);
    for (int core : {0, 1, 2}) {
        for (std::size_t i = 0; i < C.size(); ++i)
            C.data()[i] = std::sin(i + 0.7 * core);
        mo.transform(h, C, core);
        const auto full = ao2mo_full(g, C, 4);
        const auto bare = mo_hcore(h, C, 4);
        for (int p = 0; p < 4; ++p)
            for (int q = 0; q < 4; ++q) {
                double expected = bare(p, q);
                for (int i = 0; i < core; ++i)
                    expected += 2 * full(p, q, i, i) - full(p, i, q, i);
                EXPECT_NEAR(mo.inactive(p, q), expected, 1e-12);
                for (int u = 0; u < 2; ++u)
                    for (int v = 0; v < 2; ++v) {
                        EXPECT_NEAR(mo.coulomb(p, q, u, v),
                                    full(p, q, core + u, core + v), 1e-12);
                        EXPECT_NEAR(mo.exchange(p, q, u, v),
                                    full(p, core + u, q, core + v), 1e-12);
                    }
            }
    }
}

TEST(Casscf, CasscfFockMatchesFullDeterminantDensityContraction) {
    // Two active electrons with both single and double excitations.
    CiSolution active;
    active.alphas = active.betas = {1, 2};
    active.c = {0.8, 0.2, 0.2, -std::sqrt(0.28)};
    xt::xtensor<double, 2> one, full_one;
    xt::xtensor<double, 4> two, full_two;
    make_rdm12(active, 2, one, two);
    for (int core : {0, 2}) {
        for (int external : {0, 2}) {
            const int n = core + 2 + external;
            auto full = active;
            for (auto& bits : full.alphas)
                bits = (bits << core) | ((1u << core) - 1);
            full.betas = full.alphas;
            make_rdm12(full, n, full_one, full_two);
            const auto m = static_cast<std::size_t>(n);
            auto h = xt::xtensor<double, 2>::from_shape({m, m});
            auto g = xt::xtensor<double, 4>::from_shape({m, m, m, m});
            for (std::size_t i = 0; i < h.size(); ++i)
                h.data()[i] = std::cos(i + 1.0);
            for (std::size_t i = 0; i < g.size(); ++i)
                g.data()[i] = std::sin(i + 1.0);

            auto F = xt::xtensor<double, 2>::from_shape({m, m});
            F.fill(1.0);
            constexpr auto width = internal::casscf_row_width(2);
            std::vector<double> integrals(m * width), density(2 * width);
            internal::CasscfIntegrals mo(g, n, 2);
            mo.transform(h, xt::eye<double>(n), core);
            internal::casscf_fock(mo, one, two, core, integrals, density, F);
            auto space = [core](int p) {
                return (p >= core) + (p >= core + 2);
            };
            for (int p = 0; p < n; ++p)
                for (int q = 0; q < n; ++q) {
                    if (p != q && space(p) == space(q))
                        continue;
                    double expected = 0;
                    for (int r = 0; r < n; ++r) {
                        expected += h(p, r) * full_one(r, q);
                        for (int s = 0; s < n; ++s)
                            for (int t = 0; t < n; ++t)
                                expected +=
                                    g(p, r, s, t) * full_two(r, q, s, t);
                    }
                    EXPECT_NEAR(F(p, q), expected, 1e-12) << p << ", " << q;
                }
        }
    }
}
TEST(Casscf, CasscfCoreActiveCurvatureMatchesRotatedFockDerivative) {
    // Opposite-spin and same-spin pairs distinguish the two exchange terms.
    CiSolution ci;
    ci.alphas = ci.betas = {3, 5, 6};
    ci.c = {0.8, 0, 0, 0, -0.6, 0, 0, 0, 0};
    xt::xtensor<double, 2> one;
    xt::xtensor<double, 4> two;
    make_rdm12(ci, 3, one, two);
    xt::xtensor<double, 2> h = xt::eye<double>(4);
    auto g = xt::xtensor<double, 4>::from_shape({4, 4, 4, 4});
    for (int p = 0; p < 4; ++p)
        for (int q = 0; q < 4; ++q)
            for (int r = 0; r < 4; ++r)
                for (int t = 0; t < 4; ++t)
                    g(p, q, r, t) =
                        std::cos((p + 1) * (q + 1) + (r + 1) * (t + 1));
    auto F = xt::xtensor<double, 2>::from_shape({4, 4});
    auto curvature = xt::xtensor<double, 2>::from_shape({1, 3});
    constexpr auto width = internal::casscf_row_width(3);
    std::vector<double> integrals(4 * width), density(3 * width);
    internal::CasscfIntegrals mo(g, 4, 3);
    mo.transform(h, xt::eye<double>(4), 1);
    internal::casscf_fock(mo, one, two, 1, integrals, density, F);
    internal::casscf_core_active_curvature(mo, one, two, F, 1, curvature);
    for (int q = 1; q < 4; ++q) {
        auto slope = [&](double theta) {
            xt::xtensor<double, 2> U = xt::eye<double>(4);
            U(0, 0) = U(q, q) = std::cos(theta);
            U(q, 0) = std::sin(theta);
            U(0, q) = -U(q, 0);
            mo.transform(h, U, 1);
            internal::casscf_fock(mo, one, two, 1, integrals, density, F);
            return 2 * (F(q, 0) - F(0, q));
        };
        constexpr double delta = 1e-5;
        EXPECT_NEAR(curvature(0, q - 1),
                    (slope(delta) - slope(-delta)) / (2 * delta), 1e-8);
    }
}
} // namespace
