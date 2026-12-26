/// @file tests/cpu/scf/test_casscf.cpp
/// @brief Generalized Fock elements used by the orbital step.
#include "atomiverse/cpu/scf/internal/casscf_fock.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"

#include <cmath>
#include <gtest/gtest.h>

namespace {
using namespace ATV::cpu::scf;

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

            const auto F =
                ATV::cpu::scf::internal::casscf_fock(h, g, one, two, core);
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
} // namespace
