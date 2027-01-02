/// @file tests/cpu/scf/test_rys_roots.cpp
/// @brief Validation of native::rys_roots across the domain used by CPU SCF.
///
/// Check the closed-form orders 1 through 5 and the iterative orders 6 through 11 against the
/// Boys moment identity.

#ifdef ATV_HAS_HF

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/cpu/scf/rys_roots.h"

namespace
{

// Sample x at enough branch boundaries to cover every piecewise polynomial
// segment inside rys_root1..5. Values straddle libcint's branch points
// (SMALLX_LIMIT=3e-7, X<1, X<3, X<5, X<10, X<15, X<33, X<40, X>=40).
const std::vector<double> kSampleX = {
    0.0,                           // tails into the small-x polynomial.
    1e-10,                         // clearly below SMALLX_LIMIT.
    1e-8,                          // still small-x.
    5e-7,                          // just above SMALLX_LIMIT (first piecewise branch).
    1e-4,                          // small polynomial branch.
    0.3,   0.7,                    // X<1 branch.
    1.0,   1.5,  2.0,  2.5,        // X<3 branch.
    3.0,   4.0,                    // X<5 branch.
    5.5,   7.5,  9.5,              // X<10 branch.
    10.5,  12.5, 14.5,             // X<15 branch.
    16.0,  20.0, 25.0, 30.0, 32.0, // X<33 branch.
    33.5,  37.0, 39.0,             // X<40 / X<47 branches.
    41.0,  50.0, 80.0,             // large-x branches.
    120.0,                         // deep large-x polynomial cutoff.
};

// x values that exercise the iterative root finder's regimes for
// nroots 6 through 11: small-x (below SMALLX_LIMIT), the intermediate-T regime
// where closed-form Chebyshev fits degrade (the motivation for the
// iterative scheme), the libcint segment_solve breakpoint at x=11,
// and large-x (above the 35+5N analytic cutoff).
const std::vector<double> kIterX = {
    0.,     1e-10,  1e-8,   3e-7,   3.001e-7, 5e-7, 1e-3,   .05,    .5,  1.,     2.5,    5.,     8.,     10.,
    10.999, 11.,    11.001, 13.,    18.,      25.,  33.,    44.,    55., 64.999, 65.,    65.001, 69.999, 70.,
    70.001, 74.999, 75.,    75.001, 79.999,   80.,  80.001, 84.999, 85., 85.001, 89.999, 90.,    90.001, 150.,
};

/// @brief Numerically stable Boys function F_m(x) for the moment-identity
///        reference. ATV::boys_fn uses an upward recurrence that suffers
///        catastrophic cancellation for small x (the (2m-1)F_{m-1}-e
///        subtraction divided by 2x); this routine uses the convergent
///        power series for small/moderate x and the upward recurrence
///        only where it is well conditioned.
double boys_ref(int m, double x)
{
    if (x < 1e-13)
        return 1.0 / (2 * m + 1);
    if (x < 35.0)
    {
        // Power series for F_m(x): F_m = e^{-x} * sum_k x^k / [(2m+1)(2m+3)...(2m+2k+1)].
        const double e = std::exp(-x);
        double term = 1.0 / (2 * m + 1);
        double sum = term;
        for (int k = 1; k < 400; ++k)
        {
            term *= x / (m + 0.5 + k);
            sum += term;
            if (term < 1e-18 * sum)
                break;
        }
        return e * sum;
    }
    // Large x: erf form for F_0, then a well-conditioned upward recurrence.
    double fn = 0.5 * std::sqrt(M_PI / x) * std::erf(std::sqrt(x));
    const double e = std::exp(-x);
    const double inv2x = 0.5 / x;
    for (int k = 1; k <= m; ++k)
        fn = ((2 * k - 1) * fn - e) * inv2x;
    return fn;
}

} // namespace

// ── Rys quadrature moment identity (libcint-independent) ─────────────
//
// The N Rys roots u[i] and weights w[i] for parameter x must satisfy
//     sum_i w[i] * t_i^{2m} = F_m(x)
// where t_i^2 = u[i] / (1 + u[i]) is the squared raw Rys root and F_m is
// the Boys function. In exact arithmetic an N-point Rys quadrature is
// exact up to m = 2N-1. Use the stable series above near zero.
TEST(RysRoots, RysRootsSatisfiesMomentIdentity)
{
    constexpr double kMomentTol = 1e-10;
    for (int nroots = 1; nroots <= 11; ++nroots)
    {
        for (double x : nroots <= 5 ? kSampleX : kIterX)
        {
            double u[11] = {};
            double w[11] = {};
            ATV::cpu::scf::native::rys_roots(nroots, x, u, w);

            for (int i = 0; i < nroots; ++i)
            {
                EXPECT_TRUE(std::isfinite(u[i]));
                EXPECT_GT(u[i], i == 0 ? 0.0 : u[i - 1]);
                EXPECT_TRUE(std::isfinite(w[i]));
                EXPECT_GT(w[i], 0.0);
            }

            // Numerically well-conditioned moment range.
            const int m_max = 2 * nroots - 1;
            for (int m = 0; m <= m_max; ++m)
            {
                double quad = 0.0;
                for (int i = 0; i < nroots; ++i)
                {
                    // t_i^2 = u / (1 + u): the raw squared Rys root.
                    const double t2 = u[i] / (1.0 + u[i]);
                    quad += w[i] * std::pow(t2, m);
                }
                const double exact = boys_ref(m, x);
                EXPECT_NEAR(quad, exact, kMomentTol + 1e-9 * std::abs(exact))
                    << "moment identity violated at nroots=" << nroots << " x=" << x << " m=" << m;
            }
        }
    }
}

TEST(RysRoots, RysRootsRejectsUnsupportedNrootsNamingNroots)
{
    double u[11] = {};
    double w[11] = {};
    for (double x : {0., 100.})
        EXPECT_THROW(ATV::cpu::scf::native::rys_roots(12, x, u, w), std::invalid_argument);
    try
    {
        ATV::cpu::scf::native::rys_roots(12, 1.0, u, w);
        ADD_FAILURE() << "expected rys_roots(12, 1.0, ...) to throw";
    }
    catch (const std::invalid_argument& e)
    {
        EXPECT_NE(std::string(e.what()).find("nroots"), std::string::npos)
            << "exception message must name nroots, got: " << e.what();
    }
}

TEST(RysRoots, RysRootsRejectsNonPositiveNroots)
{
    double u[11] = {};
    double w[11] = {};
    EXPECT_THROW(ATV::cpu::scf::native::rys_roots(0, 1.0, u, w), std::invalid_argument);
    EXPECT_THROW(ATV::cpu::scf::native::rys_roots(-1, 1.0, u, w), std::invalid_argument);
}

#endif // ATV_HAS_HF
