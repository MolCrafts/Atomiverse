/// @file tests/cpu/minimize/test_line_search.cpp
/// @brief Unit tests for the backend-agnostic line-search numerics
///        (cpu/minimize/line_search.h) on an analytic convex quadratic.
///
/// f(x) = 1/2 x^T A x - b^T x,  grad f(x) = A x - b.  A is SPD, so f is
/// strictly convex with a unique minimizer x* = A^{-1} b. Along a descent
/// direction p the 1-D restriction phi(alpha) = f(x0 + alpha p) is a convex
/// parabola, the cleanest setting to verify the Armijo (N&W 3.6a) and
/// strong-Wolfe (N&W 3.7a/3.7b) conditions on the returned step.

#include <array>
#include <cmath>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/minimize/line_search.h"

using namespace ATV::cpu::minimizer;

namespace {

using Vec = std::array<double, 3>;

// SPD matrix with a spread of eigenvalues (well-conditioned but not trivial).
constexpr std::array<std::array<double, 3>, 3> kA = {{
    {{4.0, 1.0, 0.5}},
    {{1.0, 3.0, 0.3}},
    {{0.5, 0.3, 2.0}},
}};
constexpr Vec kB = {{1.0, -2.0, 0.5}};

Vec matvec(const Vec& x) {
    Vec r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[i] += kA[i][j] * x[j];
    return r;
}

double dot(const Vec& a, const Vec& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double energy(const Vec& x) {
    const Vec Ax = matvec(x);
    return 0.5 * dot(x, Ax) - dot(kB, x);
}

Vec grad(const Vec& x) {
    const Vec Ax = matvec(x);
    return {{Ax[0] - kB[0], Ax[1] - kB[1], Ax[2] - kB[2]}};
}

// Build the phi functor for objective f along x0 + alpha*p.
struct Phi {
    Vec x0, p;
    LsSample operator()(double alpha, bool /*need_slope*/) const {
        const Vec xt = {
            {x0[0] + alpha * p[0], x0[1] + alpha * p[1], x0[2] + alpha * p[2]}};
        LsSample s;
        s.f = energy(xt);
        s.dphi = dot(grad(xt), p);
        return s;
    }
};

// The quadratic at (3, 3, 3) with the search direction pointing UPHILL
// (p = +g, so phi'(0) > 0).
struct UphillStart {
    Vec x0, p;
    double phi0, dphi0;
};

UphillStart uphill_start() {
    const Vec x0 = {{3.0, 3.0, 3.0}};
    const Vec g0 = grad(x0);
    const Vec p = {{g0[0], g0[1], g0[2]}}; // uphill: dphi0 > 0
    return {x0, p, energy(x0), dot(g0, p)};
}

// A line function whose slope at 0 claims descent but whose every trial is
// higher than phi(0): no step can be accepted.
LsSample uphill_phi(double alpha, bool) { return LsSample{alpha, -1.0}; }

} // namespace

// ── strong_wolfe ──────────────────────────────────────────────────────────

// ac-001 / ac-008 numerics: strong-Wolfe returns alpha satisfying BOTH 3.7a
// and 3.7b, with the quasi-Newton constant c2 = 0.9 and with the CG constant
// c2 = 0.1.
TEST(LineSearch, StrongWolfeSatisfiesBothConditions) {
    struct Case {
        Vec x0;
        double c2;
        int max_evals;
    };
    for (const Case& c : {Case{{{3.0, 3.0, 3.0}}, 0.9, 30},
                          Case{{{-2.0, 5.0, 1.0}}, 0.1, 40}}) {
        SCOPED_TRACE("c2 = " + std::to_string(c.c2));
        const Vec x0 = c.x0;
        const Vec g0 = grad(x0);
        const Vec p = {{-g0[0], -g0[1], -g0[2]}}; // steepest descent
        const double phi0 = energy(x0);
        const double dphi0 = dot(g0, p); // < 0
        ASSERT_LT(dphi0, 0.0);

        const double c1 = 1e-4, c2 = c.c2;
        auto r = strong_wolfe(Phi{x0, p}, phi0, dphi0, /*alpha_init=*/1.0, c1,
                              c2, c.max_evals, /*alpha_max=*/10.0);
        ASSERT_TRUE(r.ok);
        ASSERT_GT(r.alpha, 0.0);

        // Recompute phi and phi' at the accepted step and assert both
        // conditions.
        const Phi phi{x0, p};
        const LsSample at = phi(r.alpha, true);
        EXPECT_LE(at.f, phi0 + c1 * r.alpha * dphi0);              // 3.7a
        EXPECT_LE(std::abs(at.dphi), c2 * std::abs(dphi0) + 1e-9); // 3.7b
        EXPECT_GT(r.n_grad_evals, 0);
    }
}

// ac-004: a strong-Wolfe step yields a positive curvature pair yᵀs > 0,
// which is what keeps the L-BFGS inverse-Hessian update positive definite.
TEST(LineSearch, StrongWolfeGivesPositiveCurvaturePair) {
    const Vec x0 = {{4.0, -3.0, 2.0}};
    const Vec g0 = grad(x0);
    const Vec p = {{-g0[0], -g0[1], -g0[2]}};
    const double phi0 = energy(x0);
    const double dphi0 = dot(g0, p);

    auto r = strong_wolfe(Phi{x0, p}, phi0, dphi0, 1.0, 1e-4, 0.9, 30, 10.0);
    ASSERT_TRUE(r.ok);

    // s = alpha*p, y = grad(x0 + s) - grad(x0); assert yᵀs > 0.
    const Vec s = {{r.alpha * p[0], r.alpha * p[1], r.alpha * p[2]}};
    const Vec x1 = {{x0[0] + s[0], x0[1] + s[1], x0[2] + s[2]}};
    const Vec g1 = grad(x1);
    const Vec y = {{g1[0] - g0[0], g1[1] - g0[1], g1[2] - g0[2]}};
    EXPECT_GT(dot(y, s), 0.0);
}

// Non-descent direction is rejected (ok=false) so the caller can reset p=-g.
TEST(LineSearch, StrongWolfeRejectsNonDescentDirection) {
    const UphillStart u = uphill_start();
    ASSERT_GT(u.dphi0, 0.0);
    auto rsw =
        strong_wolfe(Phi{u.x0, u.p}, u.phi0, u.dphi0, 1.0, 1e-4, 0.9, 30, 10.0);
    EXPECT_FALSE(rsw.ok);
}

TEST(LineSearch, StrongWolfeReturnsEvaluatedSufficientDecreaseFallbackAtCap) {
    // Linear descent cannot meet Wolfe curvature, but the evaluated cap is
    // an admissible Armijo step. A capped optimizer may safely select it.
    double last = 0;
    auto phi = [&](double alpha, bool) {
        last = alpha;
        return LsSample{-alpha, -1.0};
    };
    const auto result = strong_wolfe(phi, 0.0, -1.0, 1.0, 1.e-4, 0.1, 20, 0.2);
    EXPECT_FALSE(result.ok);
    EXPECT_TRUE(result.sufficient_decrease);
    EXPECT_DOUBLE_EQ(result.alpha, last);
    EXPECT_DOUBLE_EQ(result.alpha, 0.2);
}

TEST(LineSearch, StrongWolfeExhaustionDoesNotMarkUphillAlphaAcceptable) {
    const auto wolfe = strong_wolfe(uphill_phi, 0., -1., 1., 1.e-4, .9, 2, 2.);
    EXPECT_FALSE(wolfe.ok);
    EXPECT_FALSE(wolfe.sufficient_decrease);
}

// ── armijo_backtrack ──────────────────────────────────────────────────────

// ac-002: Armijo backtracking returns alpha satisfying 3.6a.
TEST(LineSearch, ArmijoBacktrackSatisfiesSufficientDecrease) {
    const Vec x0 = {{3.0, 3.0, 3.0}};
    const Vec g0 = grad(x0);
    const Vec p = {{-g0[0], -g0[1], -g0[2]}};
    const double phi0 = energy(x0);
    const double dphi0 = dot(g0, p);

    const double c1 = 1e-4;
    auto r = armijo_backtrack(Phi{x0, p}, phi0, dphi0, /*alpha_init=*/1.0, c1,
                              /*rho=*/0.5, /*max_evals=*/30,
                              /*alpha_min=*/1e-8);
    ASSERT_TRUE(r.ok);
    const Phi phi{x0, p};
    const LsSample at = phi(r.alpha, false);
    EXPECT_LE(at.f, phi0 + c1 * r.alpha * dphi0); // 3.6a
    EXPECT_EQ(r.n_grad_evals, 0);                 // Armijo is energy-only
}

// Non-descent direction is rejected (ok=false) so the caller can reset p=-g.
TEST(LineSearch, ArmijoBacktrackRejectsNonDescentDirection) {
    const UphillStart u = uphill_start();
    ASSERT_GT(u.dphi0, 0.0);
    auto rar = armijo_backtrack(Phi{u.x0, u.p}, u.phi0, u.dphi0, 1.0, 1e-4, 0.5,
                                30, 1e-8);
    EXPECT_FALSE(rar.ok);
}

TEST(LineSearch, ArmijoBacktrackExhaustionDoesNotMarkUphillAlphaAcceptable) {
    const auto armijo =
        armijo_backtrack(uphill_phi, 0., -1., 1., 1.e-4, .5, 1, 1.e-10);
    EXPECT_FALSE(armijo.ok);
    EXPECT_FALSE(armijo.sufficient_decrease);
}

TEST(LineSearch, StrongWolfeBracketsBySlopeBelowEnergyResolution) {
    // The exact quadratic 2 + 1e-18 (alpha - 0.75)^2 rounds to 2.
    auto phi = [](double a, bool) {
        const double slope = 2e-18 * (a - 0.75);
        return LsSample{
            internal::projected_energy_change(2, 2, a, -1.5e-18, slope), slope};
    };
    auto step = strong_wolfe(phi, 0, -1.5e-18, 1, 1e-4, 0.1, 20, 2);
    ASSERT_TRUE(step.ok);
    EXPECT_DOUBLE_EQ(step.alpha, 0.75);
}

TEST(LineSearch, StrongWolfeRejectsOneUlpRiseInBracketAndZoom) {
    for (double minimum : {1.0, 0.5}) {
        auto phi = [minimum](double a, bool) {
            return LsSample{std::nextafter(2.0, 3.0), 1e-18 * (a - minimum)};
        };
        auto step = strong_wolfe(phi, 2, -minimum * 1e-18, 1, 1e-4, 0.1, 20, 2);
        EXPECT_FALSE(step.ok);
        EXPECT_FALSE(step.sufficient_decrease);
        EXPECT_DOUBLE_EQ(step.alpha, 0);
    }
}
