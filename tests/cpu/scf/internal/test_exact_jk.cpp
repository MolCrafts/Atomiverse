/// @file tests/cpu/scf/internal/test_exact_jk.cpp
/// @brief Unit tests of `cpu::scf::internal::ExactJK`
///        (cpu/scf/internal/exact_jk.h): `prepare()` cache sizing and
///        argument checks, `compute()` against literal four-index
///        contractions (cached and streamed, Cartesian and spherical,
///        screened pairs, erf-attenuated), and the incremental `step()`.
///        Water, fixed synthetic densities, no SCF.

#include "../pins/wb97m_exchange.h"
#include "atomiverse/core/internal/environment.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/rys_eri.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <iterator>
#include <numbers>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <vector>
#include <xtensor/generators/xbuilder.hpp>

using namespace ATV;
using namespace ATV::cpu::scf;

namespace
{
cpu::Frame water()
{
    cpu::Frame f(3);
    const int z[] = {8, 1, 1};
    const double xyz[][3] = {{0, 0, 0.1173}, {0, 0.7572, -0.4692}, {0, -0.7572, -0.4692}};
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_atomic_number)[i] = z[i];
        f.span(kAtom_x)[i] = xyz[i][0];
        f.span(kAtom_y)[i] = xyz[i][1];
        f.span(kAtom_z)[i] = xyz[i][2];
    }
    f.box = cpu::Box::cubic(50);
    return f;
}

/// Stretch both O-H bonds along x to exercise screening.
cpu::Frame separated_water(double stretch = 30.)
{
    auto f = water();
    f.span(kAtom_x)[1] = -stretch;
    f.span(kAtom_x)[2] = stretch;
    return f;
}

// Independent literal four-index contractions test every symmetry degeneracy
// and, unlike symmetric-only comparisons, detect transposed GHF exchange.
void check(BasisSet basis, bool nonsymmetric, double stretch = 0.)
{
    const auto f = (stretch != 0.0) ? separated_water(stretch) : water();
    internal::IntegralWorkspace ints(f, basis, 0, true);
    const int n = ints.n_basis;
    RealMatrix P = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            P(i, j) = std::sin(nonsymmetric ? i + 2.1 * j : i + j + 0.2);
    }
    RealMatrix Jref = xt::zeros<double>({n, n});
    RealMatrix Kref = Jref;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k < n; ++k)
            {
                for (int l = 0; l < n; ++l)
                {
                    Jref(i, j) += ints.ERI(i, j, k, l) * P(l, k);
                    Kref(i, k) += ints.ERI(i, j, k, l) * P(j, l);
                }
            }
        }
    }
    // Removing the dense reference forces real shell construction / screening.
    ints.ERI = {};
    internal::ExactJK engine;
    for (double mb : {4000.0, 0.0, 4000.0})
    {
        engine.prepare(ints.view(), mb);
        RealMatrix J;
        RealMatrix K;
        engine.compute(P, J, K);
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                EXPECT_NEAR(J(i, j), Jref(i, j), 2e-10);
                EXPECT_NEAR(K(i, j), Kref(i, j), 2e-10);
            }
        }
    }
}

// Literal J[P] and K[P] from a dense ERI tensor (working basis).
void literal_jk(const xt::xtensor<double, 4>& eri, const RealMatrix& P, RealMatrix& J, RealMatrix& K)
{
    const int n = static_cast<int>(P.shape()[0]);
    J = xt::zeros<double>({n, n});
    K = J;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k < n; ++k)
            {
                for (int l = 0; l < n; ++l)
                {
                    J(i, j) += eri(i, j, k, l) * P(l, k);
                    K(i, k) += eri(i, j, k, l) * P(j, l);
                }
            }
        }
    }
}

RealMatrix test_density(int n, double phase)
{
    RealMatrix P = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            P(i, j) = std::sin(i + 2.1 * j + phase);
    }
    return P;
}

void expect_close(const RealMatrix& a, const RealMatrix& b, double tol)
{
    ASSERT_EQ(a.shape(), b.shape());
    for (std::size_t i = 0; i < a.size(); ++i)
        EXPECT_NEAR(a.data()[i], b.data()[i], tol);
}
} // namespace

// ── prepare ──────────────────────────────────────────────────────────

TEST(ExactJK, ExpandUnscreenedCoulombRestoresWorkingBasis)
{
    internal::IntegralWorkspace ints(water(), BasisSet::STO3G, 0, true);
    auto reference = std::move(ints.ERI);
    ints.ERI = {};
    internal::ExactJK engine;
    const auto n = reference.shape(0);
    // The large cutoff deliberately omits nonzero Cartesian integrals.
    for (double threshold : {1e-13, 0.2})
    {
        engine.prepare(ints.view(), 4000, false, 0, threshold);
        xt::xtensor<double, 3> packed;
        ASSERT_TRUE(engine.expand_unscreened_coulomb(packed, false));
        ASSERT_EQ(packed.shape(), (std::array{n, n, n * (n + 1) / 2}));
        for (std::size_t a = 0; a < n; ++a)
        {
            for (std::size_t b = 0; b < n; ++b)
            {
                for (std::size_t c = 0; c < n; ++c)
                {
                    for (std::size_t d = 0; d <= c; ++d)
                        EXPECT_NEAR(packed(a, b, c * (c + 1) / 2 + d), reference(a, b, c, d), 1e-12);
                }
            }
        }
    }
}

TEST(ExactJK, ExpandUnscreenedCoulombKeepsNonzeroPairsWithUnderflowedSelfIntegral)
{
    auto frame = separated_water(36.);
    frame.span(kAtom_atomic_number)[0] = 1;
    internal::IntegralWorkspace ints(frame, BasisSet::STO3G, 1, false);
    internal::ExactJK engine;
    engine.prepare(ints.view());
    xt::xtensor<double, 3> packed;
    ASSERT_TRUE(engine.expand_unscreened_coulomb(packed, false));
    // For two H 1s functions the slowest Gaussian decays as
    // exp(-0.1688554 R²/2) with R in Bohr. At 36 Å the product is
    // positive but its square underflows. At 72 Å the product vanishes.
    EXPECT_GT(packed(1, 0, 0), 0.);
    EXPECT_DOUBLE_EQ(packed(1, 0, 1), 0.);
    EXPECT_DOUBLE_EQ(packed(2, 1, 0), 0.);
}

TEST(ExactJK, ExpandUnscreenedCoulombRejectsScreenedSphericalCache)
{
    internal::IntegralWorkspace ints(separated_water(), BasisSet::Def2SVP, 0, false);
    internal::ExactJK engine;
    engine.prepare(ints.view(), 4000);
    xt::xtensor<double, 3> packed;
    ASSERT_TRUE(ints.view().spherical());
    EXPECT_FALSE(engine.expand_unscreened_coulomb(packed, true));
    EXPECT_EQ(packed.size(), 0u);
}

TEST(ExactJK, UnpackCoulombCacheRowClearsScreenedPair)
{
    internal::IntegralWorkspace ints(separated_water(), BasisSet::STO3G, 0, false);
    internal::ExactJK engine;
    engine.prepare(ints.view(), 4000.);
    ASSERT_TRUE(engine.cached());
    // The last two AOs are H 1s functions 60 Å apart. Their product is
    // below the Schwarz cutoff, so every entry of this row is zero.
    const auto n = static_cast<std::size_t>(ints.n_basis);
    std::vector<double> row(n * n, 1.);
    engine.unpack_coulomb_cache_row(n * (n - 1) / 2 + n - 2, row.data());
    EXPECT_TRUE(std::ranges::all_of(row, [](double value) { return value == 0.; }));
}

TEST(ExactJK, ConstructorRefinesOmittedQuartetsWithoutChangingSource)
{
    auto f = water();
    f.span(kAtom_x)[1] = 4;
    f.span(kAtom_x)[2] = -4;
    internal::IntegralWorkspace ints(f, BasisSet::STO3G);
    internal::ExactJK original;
    original.prepare(ints.view());
    ASSERT_TRUE(original.cached());
    const internal::ExactJK refined(ints.view(), original, 1e-24);
    const auto dense = ints.view().eri_working();
    const int n = ints.n_basis;
    // The two outer H functions have a nonzero self interaction below
    // the SCF Schwarz cutoff. Refinement must recover it.
    const int a = n - 1;
    const int b = n - 2;
    const auto pair = a * (a + 1) / 2 + b;
    std::vector<double> row(static_cast<std::size_t>(n) * n);
    original.unpack_coulomb_cache_row(pair, row.data());
    ASSERT_EQ(row[a * n + b], 0.);
    ASSERT_GT(dense(a, b, a, b), 1e-24);
    refined.unpack_coulomb_cache_row(pair, row.data());
    EXPECT_NEAR(row[a * n + b], dense(a, b, a, b), 1e-24);
    EXPECT_NEAR(row[0], dense(a, b, 0, 0), 1e-18);
    const internal::ExactJK complete(ints.view(), original, 0.);
    EXPECT_EQ(complete.coulomb_cache_frobenius_bound(), 0.);
    complete.unpack_coulomb_cache_row(pair, row.data());
    EXPECT_NEAR(row[a * n + b], dense(a, b, a, b), 1e-24);
    original.unpack_coulomb_cache_row(pair, row.data());
    EXPECT_EQ(row[a * n + b], 0.);
    EXPECT_THROW((internal::ExactJK{ints.view(), original, -1.}), std::invalid_argument);
    EXPECT_THROW((internal::ExactJK{ints.view(), original, 1e-10}), std::invalid_argument);
}

// A positive budget caches the packed pair-of-pairs triangle, a zero budget
// streams; re-preparing switches back. Compact and screened (separated)
// water, Cartesian and spherical.
TEST(ExactJK, PrepareSizesCacheFromMemoryBudget)
{
    for (BasisSet basis : {BasisSet::STO3G, BasisSet::Def2SVP})
    {
        for (bool separated : {false, true})
        {
            const auto f = separated ? separated_water() : water();
            internal::IntegralWorkspace ints(f, basis);
            internal::ExactJK engine;
            for (double mb : {4000.0, 0.0, 4000.0})
            {
                engine.prepare(ints.view(), mb);
                EXPECT_EQ(engine.cached(), mb > 0);
                if (mb > 0)
                {
                    const std::size_t nc = ints.n_basis;
                    const auto np = nc * (nc + 1) / 2;
                    EXPECT_EQ(engine.cache_bytes(), np * (np + 1) / 2 * sizeof(double));
                }
                else
                {
                    EXPECT_EQ(engine.cache_bytes(), 0u);
                }
            }
        }
    }
}

TEST(ExactJK, CoulombCacheFrobeniusBoundCountsScreenedPairs)
{
    internal::IntegralWorkspace ints(separated_water(), BasisSet::STO3G, 0, false);
    internal::ExactJK engine;
    engine.prepare(ints.view(), 0.0);
    EXPECT_FALSE(engine.coulomb_cache_frobenius_bound());
    engine.prepare(ints.view(), 4000.0);
    const auto bound = engine.coulomb_cache_frobenius_bound();
    const auto screening = engine.coulomb_cache_screening_bound();
    ASSERT_TRUE(bound);
    ASSERT_TRUE(screening);
    EXPECT_GT(*bound, 0.0);
    EXPECT_LT(*bound, ints.n_basis * ints.n_basis * *screening);
}

TEST(ExactJK, PreparePreservesEvenAndOddInversionPartners)
{
    // Inversion of all coordinates multiplies an AO quartet by (-1)^sum(l).
    // Include a fixed oxygen center and two exchanged carbon centers, then
    // break inversion with a displacement smaller than a geometry tolerance.
    auto frame = water();
    frame.span(kAtom_atomic_number)[1] = 6;
    frame.span(kAtom_atomic_number)[2] = 6;
    frame.span(kAtom_z)[1] = 0.5;
    frame.span(kAtom_z)[2] = -0.5;
    for (auto basis : {BasisSet::STO3G, BasisSet::Def2SVP})
    {
        for (double shift : {0., 1e-9})
        {
            frame.span(kAtom_z)[0] = shift;
            internal::IntegralWorkspace ints(frame, basis);
            const auto dense = ints.view().eri_working();
            internal::ExactJK engine;
            engine.prepare(ints.view(), 4000, false, 0., 0.);
            const int n = ints.n_basis;
            std::vector<double> row(static_cast<std::size_t>(n) * n);
            for (int a = 0; a < n; ++a)
            {
                for (int b = 0; b <= a; ++b)
                {
                    engine.unpack_coulomb_cache_row(a * (a + 1) / 2 + b, row.data());
                    for (int c = 0; c < n; ++c)
                    {
                        for (int d = 0; d <= c; ++d)
                            ASSERT_NEAR(row[c * n + d], dense(a, b, c, d), 1e-12);
                    }
                }
            }
        }
    }
}

TEST(ExactJK, PrepareReusesOnlyStationaryQuartets)
{
    for (auto basis : {BasisSet::STO3G, BasisSet::Def2SVP})
    {
        internal::IntegralWorkspace center(water(), basis, 0, false);
        internal::ExactJK reference;
        reference.prepare(center.view());
        for (auto f : {water(), separated_water()})
        {
            f.span(kAtom_y)[1] += 0.002;
            internal::IntegralWorkspace moved(f, basis, 0, false);
            internal::ExactJK fresh;
            internal::ExactJK reused;
            auto view = moved.view();
            fresh.prepare(view);
            view.central_jk = &reference;
            reused.prepare(view);
            const std::size_t n = view.n_basis;
            std::vector<double> expected(n * n);
            std::vector<double> actual(n * n);
            for (std::size_t i = 0; i < n * (n + 1) / 2; ++i)
            {
                fresh.unpack_coulomb_cache_row(i, expected.data());
                reused.unpack_coulomb_cache_row(i, actual.data());
                ASSERT_EQ(actual, expected);
            }
        }
    }
}

TEST(ExactJK, PrepareUsesRequestedSchwarzCutoff)
{
    internal::IntegralWorkspace ints(water(), BasisSet::STO3G);
    internal::ExactJK engine;
    engine.prepare(ints.view());
    const auto standard = engine.coulomb_cache_screening_bound();
    ASSERT_TRUE(standard);
    engine.prepare(ints.view(), 4000.0, false, 0.0, 1e-30);
    const auto tight = engine.coulomb_cache_screening_bound();
    ASSERT_TRUE(tight);
    EXPECT_GT(*tight, 0.0);
    EXPECT_NEAR(*tight / *standard, 1e-17, 1e-31);
}

TEST(ExactJK, PrepareRejectsInvalidSchwarzCutoff)
{
    internal::IntegralWorkspace ints(water(), BasisSet::STO3G);
    internal::ExactJK engine;
    for (double cutoff : {-1.0, static_cast<double>(NAN)})
        EXPECT_THROW(engine.prepare(ints.view(), 4000.0, false, 0.0, cutoff), std::invalid_argument);
}

TEST(ExactJK, PrepareRejectsNegativeOrNanMemoryBudget)
{
    auto f = water();
    internal::IntegralWorkspace ints(f, BasisSet::STO3G);
    internal::ExactJK engine;
    EXPECT_THROW(engine.prepare(ints.view(), -1), std::invalid_argument);
    EXPECT_THROW(engine.prepare(ints.view(), NAN), std::invalid_argument);
}

// ── compute ──────────────────────────────────────────────────────────

TEST(ExactJK, ComputeMatchesLiteralJKForSymmetricDensity)
{
    // Include full SIMD batches, scalar tails and equal-pair exchange terms.
    check(BasisSet::Def2SVP, false);
    check(BasisSet::STO3G, false);
}
TEST(ExactJK, ComputeMatchesLiteralJKForNonsymmetricDensity) { check(BasisSet::STO3G, true); }
TEST(ExactJK, ComputeMatchesLiteralJKForSphericalDShells) { check(BasisSet::Def2SVP, true); }
TEST(ExactJK, ComputeMatchesLiteralJKForScreenedCartesianPairs) { check(BasisSet::STO3G, true, 30.); }
TEST(ExactJK, ComputeMatchesLiteralJKForScreenedSphericalPairs) { check(BasisSet::Def2SVP, true, 30.); }
TEST(ExactJK, ComputeMatchesLiteralJKForScreenedSymmetricSphericalPairs)
{
    check(BasisSet::Def2SVP, false, 30.);
    // Diffuse pairs survive individually while their products are screened.
    check(BasisSet::Def2SVP, false, 12.);
}

TEST(ExactJK, ComputeRepeatsSymmetricContractionExactly)
{
    for (bool screened : {false, true})
    {
        internal::IntegralWorkspace ints(screened ? separated_water() : water(), BasisSet::Def2SVP, 0, !screened);
        internal::ExactJK engine;
        engine.prepare(ints.view(), 4000.);
        ASSERT_TRUE(engine.cached());
        const int n = ints.n_basis;
        RealMatrix p = xt::zeros<double>({n, n});
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
                p(i, j) = std::sin(i + j + 0.2);
        }
        RealMatrix j;
        RealMatrix k;
        RealMatrix repeated_j;
        RealMatrix repeated_k;
        const int previous = omp_get_max_threads();
        omp_set_num_threads(4);
        engine.compute(p, j, k);
        // The frozen dimer requests an extra fragment J. The first polarization
        // sweep must refresh the folded density and reuse the output buffers.
        RealMatrix zero = xt::zeros<double>({n, n});
        RealMatrix fragment_j;
        const internal::JKRequest frozen[] = {{&p, &repeated_j, &repeated_k}, {&zero, &fragment_j}};
        engine.compute(frozen);
        const auto* j_data = repeated_j.data();
        const auto* k_data = repeated_k.data();
        engine.compute(zero, repeated_j, repeated_k);
        EXPECT_EQ(repeated_j.data(), j_data);
        EXPECT_EQ(repeated_k.data(), k_data);
        expect_close(repeated_j, zero, 0.);
        expect_close(repeated_k, zero, 0.);
        engine.compute(p, repeated_j, repeated_k);
        omp_set_num_threads(previous);
        EXPECT_TRUE(std::equal(j.begin(), j.end(), repeated_j.begin()));
        EXPECT_TRUE(std::equal(k.begin(), k.end(), repeated_k.begin()));
    }
}

TEST(ExactJK, ComputeMatchesLiteralJKWithFourThreads)
{
    // ATV_BUILD_HF requires OpenMP.
    const int previous = omp_get_max_threads();
    omp_set_num_threads(4);
    check(BasisSet::STO3G, true);
    omp_set_num_threads(previous);
}

TEST(ExactJK, ComputeExchangeOnlyMatchesLiteralSkewAndGeneralDensities)
{
    for (const auto& frame : {water(), separated_water(12.), separated_water()})
    {
        internal::IntegralWorkspace ints(frame, BasisSet::Def2SVP, 0, true);
        const RealMatrix p = test_density(ints.n_basis, 0.7);
        const RealMatrix skew = p - xt::transpose(p);
        const RealMatrix symmetric = p + xt::transpose(p);
        RealMatrix j;
        RealMatrix k;
        RealMatrix ks;
        RealMatrix ksym;
        literal_jk(ints.ERI, p, j, k);
        literal_jk(ints.ERI, skew, j, ks);
        literal_jk(ints.ERI, symmetric, j, ksym);
        ints.ERI = {};
        internal::ExactJK engine;
        engine.prepare(ints.view());
        ASSERT_TRUE(engine.cached());
        RealMatrix general;
        RealMatrix imaginary;
        RealMatrix real;
        const internal::JKRequest requests[] = {
            {&p, nullptr, &general, -0.3}, {&skew, nullptr, &imaginary, 0.8}, {&symmetric, nullptr, &real, -1.}};
        const int previous = omp_get_max_threads();
        for (int threads : {1, 4})
        {
            omp_set_num_threads(threads);
            engine.compute(requests);
            expect_close(general, RealMatrix(-0.3 * k), 2e-10);
            expect_close(real, RealMatrix(-ksym), 2e-10);
            expect_close(imaginary, RealMatrix(0.8 * ks), 2e-10);
        }
        omp_set_num_threads(previous);
    }
}

TEST(CoulombStep, StepReusesOutputForCachedAndStreamedSphericalDensities)
{
    internal::IntegralWorkspace ints(water(), BasisSet::Def2SVP, 0, true);
    const auto p = test_density(ints.n_basis, 0.);
    const auto q = test_density(ints.n_basis, 0.7);
    RealMatrix jp;
    RealMatrix jq;
    RealMatrix exchange;
    literal_jk(ints.ERI, p, jp, exchange);
    literal_jk(ints.ERI, q, jq, exchange);
    ints.ERI = {};
    for (double mb : {4000., 0.})
    {
        internal::ExactJK::CoulombStep coulomb(ints.view(), mb, 1e-16);
        const auto& first = coulomb.step(p);
        expect_close(first, jp, 2e-10);
        const auto* storage = first.data();
        const auto& second = coulomb.step(q);
        EXPECT_EQ(storage, second.data());
        expect_close(second, jq, 2e-10);
    }
}

// One pass over several densities: J-only, scaled K-only and J+K requests
// reproduce the literal contractions (cached and streamed, spherical d).
TEST(ExactJK, ComputeServesJOnlyScaledKOnlyAndJKRequests)
{
    auto f = water();
    internal::IntegralWorkspace ints(f, BasisSet::Def2SVP, 0, true);
    const int n = ints.n_basis;
    const RealMatrix P0 = test_density(n, 0.0);
    const RealMatrix P1 = test_density(n, 0.7);
    const RealMatrix P2 = test_density(n, 1.9);
    RealMatrix J0;
    RealMatrix K0;
    RealMatrix J1;
    RealMatrix K1;
    RealMatrix J2;
    RealMatrix K2;
    literal_jk(ints.ERI, P0, J0, K0);
    literal_jk(ints.ERI, P1, J1, K1);
    literal_jk(ints.ERI, P2, J2, K2);
    const RealMatrix symmetric = P1 + xt::transpose(P1);
    RealMatrix Js;
    RealMatrix Ks;
    literal_jk(ints.ERI, symmetric, Js, Ks);
    ints.ERI = {};
    internal::ExactJK engine;
    for (double mb : {4000.0, 0.0})
    {
        engine.prepare(ints.view(), mb);
        engine.reserve_contraction(2, 2);
        RealMatrix Ja = xt::zeros<double>({n, n});
        RealMatrix Kb = xt::zeros<double>({n, n});
        RealMatrix Jc = xt::zeros<double>({n, n});
        RealMatrix Kc = xt::zeros<double>({n, n});
        const auto* ja = Ja.data();
        const auto* kb = Kb.data();
        const auto* jc = Jc.data();
        const auto* kc = Kc.data();
        const internal::JKRequest requests[] = {
            {&P0, &Ja, nullptr, 1.0, 0}, {&P1, nullptr, &Kb, -0.3, 1}, {&P2, &Jc, &Kc, 0.5, 2}};
        engine.compute(requests);
        EXPECT_EQ(ja, Ja.data());
        EXPECT_EQ(kb, Kb.data());
        EXPECT_EQ(jc, Jc.data());
        EXPECT_EQ(kc, Kc.data());
        expect_close(Ja, J0, 2e-10);
        expect_close(Kb, RealMatrix(-0.3 * K1), 2e-10);
        expect_close(Jc, J2, 2e-10);
        expect_close(Kc, RealMatrix(0.5 * K2), 2e-10);

        const internal::JKRequest mixed[] = {{&P0, &Ja, nullptr, 1.0, 0}, {&symmetric, &Jc, &Kc, 0.5, 1}};
        engine.compute(mixed);
        EXPECT_EQ(ja, Ja.data());
        EXPECT_EQ(jc, Jc.data());
        EXPECT_EQ(kc, Kc.data());
        expect_close(Ja, J0, 2e-10);
        expect_close(Jc, Js, 2e-10);
        expect_close(Kc, RealMatrix(0.5 * Ks), 2e-10);
    }
}

TEST(ExactJK, ComputeServesSeparateDensitiesFromCache)
{
    auto f = water();
    internal::IntegralWorkspace ints(f, BasisSet::Def2SVP, 0, true);
    const RealMatrix PJ = test_density(ints.n_basis, 0.7);
    const RealMatrix PK = PJ + xt::transpose(PJ);
    const RealMatrix PB = test_density(ints.n_basis, 1.9);
    RealMatrix Jref;
    RealMatrix Kref;
    RealMatrix KBref;
    RealMatrix unused;
    literal_jk(ints.ERI, PB, unused, KBref);
    literal_jk(ints.ERI, PJ, Jref, unused);
    literal_jk(ints.ERI, PK, unused, Kref);
    ints.ERI = {};

    internal::ExactJK engine;
    engine.prepare(ints.view(), 4000.0);
    ASSERT_TRUE(engine.cached());
    RealMatrix J;
    RealMatrix K;
    const internal::JKRequest requests[] = {{&PJ, &J, nullptr, 1.0, 0}, {&PK, nullptr, &K, -0.3, 1}};
    engine.compute(requests);
    expect_close(J, Jref, 2e-10);
    expect_close(K, RealMatrix(-0.3 * Kref), 2e-10);

    RealMatrix KB;
    const internal::JKRequest spin[] = {requests[0], requests[1], {&PB, nullptr, &KB, 0.5, 2}};
    engine.compute(spin);
    expect_close(J, Jref, 2e-10);
    expect_close(K, RealMatrix(-0.3 * Kref), 2e-10);
    expect_close(KB, RealMatrix(0.5 * KBref), 2e-10);

    // K[B + B^T] = K[B] + K[B]^T by pair interchange in the literal sum.
    const RealMatrix symmetric = PB + xt::transpose(PB);
    const internal::JKRequest folded[] = {requests[0], requests[1], {&symmetric, nullptr, &KB, 0.5, 2}};
    engine.compute(folded);
    expect_close(J, Jref, 2e-10);
    expect_close(K, RealMatrix(-0.3 * Kref), 2e-10);
    expect_close(KB, RealMatrix(0.5 * (KBref + xt::transpose(KBref))), 2e-10);
}

// Per-block-pair density screening must keep every quartet a sparse density
// touches: a density living on one AO pair still gives the literal J/K.
TEST(ExactJK, ComputeKeepsQuartetsTouchedByLocalizedDensity)
{
    auto f = water();
    internal::IntegralWorkspace ints(f, BasisSet::STO3G, 0, true);
    const int n = ints.n_basis;
    RealMatrix P = xt::zeros<double>({n, n});
    P(5, 2) = 1e-3;
    P(2, 5) = 2e-3;
    RealMatrix Jref;
    RealMatrix Kref;
    literal_jk(ints.ERI, P, Jref, Kref);
    ints.ERI = {};
    internal::ExactJK engine;
    engine.prepare(ints.view(), 0.0);
    RealMatrix J;
    RealMatrix K;
    engine.compute(P, J, K);
    expect_close(J, Jref, 1e-13);
    expect_close(K, Kref, 1e-13);
}

// The erf(omega r)/r engine matches a literal contraction over the Rys
// erf-attenuated block integrals; omega = 0 is the bare Coulomb operator.
TEST(ExactJK, ComputeMatchesLiteralErfAttenuatedExchange)
{
    auto f = water();
    internal::IntegralWorkspace ints(f, BasisSet::STO3G, 0, true);
    const int n = ints.n_basis;
    const double omega = 0.33;
    const ShellBlockPairList pairs{ints.view(), 0.0};
    xt::xtensor<double, 4> eri = xt::zeros<double>({n, n, n, n});
    std::vector<double> block;
    for (const auto& A : pairs.blocks)
    {
        for (const auto& B : pairs.blocks)
        {
            for (const auto& C : pairs.blocks)
            {
                for (const auto& D : pairs.blocks)
                {
                    block.assign(static_cast<std::size_t>(A.n_cart) * B.n_cart * C.n_cart * D.n_cart, 0.0);
                    native::rys_eri_erf_block(A, B, C, D, omega, block.data());
                    std::size_t q = 0;
                    for (int a = 0; a < A.n_cart; ++a)
                    {
                        for (int b = 0; b < B.n_cart; ++b)
                        {
                            for (int c = 0; c < C.n_cart; ++c)
                            {
                                for (int d = 0; d < D.n_cart; ++d)
                                    eri(A.ao_start + a, B.ao_start + b, C.ao_start + c, D.ao_start + d) = block[q++];
                            }
                        }
                    }
                }
            }
        }
    }
    const RealMatrix P = test_density(n, 0.4);
    RealMatrix Jref;
    RealMatrix Kref;
    RealMatrix Jc;
    RealMatrix Kc;
    literal_jk(eri, P, Jref, Kref);
    literal_jk(ints.ERI, P, Jc, Kc);
    internal::ExactJK lr;
    internal::ExactJK coulomb;
    for (double mb : {4000.0, 0.0})
    {
        lr.prepare(ints.view(), mb, false, omega);
        RealMatrix K;
        const internal::JKRequest request{&P, nullptr, &K, 1.0, 0};
        lr.compute(std::span<const internal::JKRequest>(&request, 1));
        expect_close(K, Kref, 1e-11);
        coulomb.prepare(ints.view(), mb, false, 0.0);
        RealMatrix J0;
        RealMatrix K0;
        coulomb.compute(P, J0, K0);
        expect_close(K0, Kc, 2e-10);
    }
}

TEST(ExactJK, PrepareRejectsNegativeOmega)
{
    auto f = water();
    internal::IntegralWorkspace ints(f, BasisSet::STO3G);
    internal::ExactJK lr;
    EXPECT_THROW(lr.prepare(ints.view(), 0.0, false, -1.0), std::invalid_argument);
}

// ── step ─────────────────────────────────────────────────────────────

TEST(ExactJK, PrepareStepReusesDirectOutputStorage)
{
    // At zero density all J and K entries vanish. Neither the initial
    // build nor the incremental update may replace prepared output buffers.
    internal::IntegralWorkspace ints(water(), BasisSet::Def2SVP);
    internal::ExactJK engine;
    engine.prepare(ints.view(), 0.);
    RealMatrix p = xt::zeros<double>({ints.n_basis, ints.n_basis});
    RealMatrix j;
    RealMatrix k;
    const internal::JKRequest requests[] = {{&p, &j, &k}};
    engine.prepare_step(requests);
    ASSERT_EQ(j.shape(), p.shape());
    ASSERT_EQ(k.shape(), p.shape());
    const auto* j_data = j.data();
    const auto* k_data = k.data();
    for (int i = 0; i < 2; ++i)
    {
        engine.step(requests);
        EXPECT_EQ(j.data(), j_data);
        EXPECT_EQ(k.data(), k_data);
        EXPECT_EQ(xt::amax(xt::abs(j))(), 0.);
        EXPECT_EQ(xt::amax(xt::abs(k))(), 0.);
    }
}

TEST(ExactJK, StepMatchesComputePerChannelAcrossGeometryReset)
{
    auto f = water();
    internal::IntegralWorkspace ints(f, BasisSet::STO3G);
    internal::ExactJK engine;
    engine.prepare(ints.view(), 0);
    const int n = ints.n_basis;
    for (int geometry = 0; geometry < 2; ++geometry)
    {
        if (geometry)
        {
            f.span(kAtom_x)[1] += .1;
            ints = internal::IntegralWorkspace(f, BasisSet::STO3G);
            engine.prepare(ints.view(), 0);
        }
        for (int iteration = 0; iteration < 3; ++iteration)
        {
            for (int channel = 0; channel < 4; ++channel)
            {
                RealMatrix P = xt::zeros<double>({n, n});
                for (int i = 0; i < n; ++i)
                {
                    for (int j = 0; j < n; ++j)
                        P(i, j) = std::sin(i + 1.2 * j + channel) + iteration * 1e-3 * std::cos(i + j);
                }
                RealMatrix J;
                RealMatrix K;
                RealMatrix Jref;
                RealMatrix Kref;
                engine.step(P, J, K, channel);
                engine.compute(P, Jref, Kref);
                for (std::size_t i = 0; i < J.size(); ++i)
                {
                    EXPECT_NEAR(J.data()[i], Jref.data()[i], 2e-10);
                    EXPECT_NEAR(K.data()[i], Kref.data()[i], 2e-10);
                }
            }
        }
    }
}

TEST(ExactJK, StepRetainsSmallCoreDensityIncrement)
{
    auto f = water();
    internal::IntegralWorkspace ints(f, BasisSet::STO3G, 0, true);
    const int n = ints.n_basis;
    RealMatrix delta = xt::zeros<double>({n, n});
    delta(0, 0) = 1e-14;
    RealMatrix Jref;
    RealMatrix Kref;
    literal_jk(ints.ERI, delta, Jref, Kref);
    // The oxygen core contribution lies below the whole trace budget
    // but above its per-row share.
    ASSERT_GT(Jref(0, 0), 1e-13 / n);
    ASSERT_LT(Jref(0, 0), 1e-13);
    ints.ERI = {};
    internal::ExactJK engine;
    engine.prepare(ints.view(), 0.0);
    RealMatrix P = xt::zeros<double>({n, n});
    RealMatrix J;
    RealMatrix K;
    engine.step(P, J, K);
    engine.step(delta, J, K);
    EXPECT_NEAR(J(0, 0), Jref(0, 0), 1e-26);
    EXPECT_NEAR(K(0, 0), Kref(0, 0), 1e-26);
}

// Incremental multi-request steps track each channel; a changed exchange
// scale on a channel restarts its history instead of mixing scales.
TEST(ExactJK, StepRestartsChannelHistoryOnScaleChange)
{
    auto f = water();
    internal::IntegralWorkspace ints(f, BasisSet::STO3G);
    internal::ExactJK engine;
    engine.prepare(ints.view(), 0);
    const int n = ints.n_basis;
    for (int it = 0; it < 3; ++it)
    {
        const RealMatrix Pt = test_density(n, 0.1 * it);
        const RealMatrix Pa = test_density(n, 1.0 + 0.1 * it);
        const double scale = it == 2 ? 0.25 : 0.5;
        RealMatrix J;
        RealMatrix K;
        RealMatrix Jref;
        RealMatrix Kref;
        RealMatrix Jdummy;
        RealMatrix Kref_a;
        const internal::JKRequest step[] = {{&Pt, &J, nullptr, 1.0, 0}, {&Pa, nullptr, &K, scale, 1}};
        engine.step(step);
        engine.compute(Pt, Jref, Kref);
        engine.compute(Pa, Jdummy, Kref_a);
        expect_close(J, Jref, 2e-10);
        expect_close(K, RealMatrix(scale * Kref_a), 2e-10);
    }
}

TEST(ExactJK, StepRejectsChannelRequestedTwice)
{
    auto f = water();
    internal::IntegralWorkspace ints(f, BasisSet::STO3G);
    internal::ExactJK engine;
    engine.prepare(ints.view(), 0);
    RealMatrix J;
    RealMatrix K;
    const RealMatrix P = test_density(ints.n_basis, 0.0);
    const internal::JKRequest twice[] = {{&P, &J, nullptr, 1.0, 0}, {&P, nullptr, &K, 1.0, 0}};
    EXPECT_THROW(engine.step(twice), std::invalid_argument);
}

#include "../pins/spin_exchange.h"

namespace
{
// CTest pins its own environment, and other test translation units may set
// the process OMP default during initialization. Honor the explicit environment
// for these scoped qualifications and record an actual team witness.
struct DirectThreads
{
    int previous = omp_get_max_threads(), dynamic = omp_get_dynamic();
    DirectThreads()
    {
        const char* value = ATV::detail::environment("OMP_NUM_THREADS");
        const int requested = value ? std::stoi(value) : previous;
        if (requested <= 0)
            throw std::invalid_argument("invalid test OMP team");
        omp_set_dynamic(0);
        omp_set_num_threads(requested);
        int observed = 0;
#pragma omp parallel
        {
#pragma omp single
            observed = omp_get_num_threads();
        }
        EXPECT_EQ(observed, requested);
        ::testing::Test::RecordProperty("observed_omp_threads", observed);
    }
    DirectThreads(const DirectThreads&) = delete;
    DirectThreads& operator=(const DirectThreads&) = delete;
    DirectThreads(DirectThreads&&) = delete;
    DirectThreads& operator=(DirectThreads&&) = delete;
    ~DirectThreads()
    {
        omp_set_num_threads(previous);
        omp_set_dynamic(dynamic);
    }
};
void expect_spin_pin(const RealMatrix& matrix, const std::vector<double>& pin, double scale = 1.0)
{
    ASSERT_EQ(matrix.size(), pin.size());
    double error = 0;
    for (std::size_t i = 0; i < pin.size(); ++i)
    {
        ASSERT_TRUE(std::isfinite(matrix.data()[i]));
        error = std::max(error, std::abs(matrix.data()[i] - scale * pin[i]));
    }
    EXPECT_LE(error, 1e-8);
}

// Pins [begin, end). history: repeated/changed/restored densities on each
// pin. geometry: a genuine geometry change and restore on the last pin.
template <class Pins>
void spin_pins(double budget, const Pins& pins, std::size_t begin = 0, std::size_t end = SIZE_MAX, bool history = true,
               bool geometry = true)
{
    DirectThreads threads;
    cpu::Frame f(3);
    const int z[] = {8, 1, 1};
    const double xyz[][3] = {{0, 0, 0}, {1.41, 1.09, -.22}, {-1.28, 1.13, .62}};
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_atomic_number)[i] = z[i];
        f.span(kAtom_x)[i] = units::convert(xyz[i][0], units::Length::Bohr, units::Length::Angstrom);
        f.span(kAtom_y)[i] = units::convert(xyz[i][1], units::Length::Bohr, units::Length::Angstrom);
        f.span(kAtom_z)[i] = units::convert(xyz[i][2], units::Length::Bohr, units::Length::Angstrom);
    }
    internal::ExactJK full;
    internal::ExactJK lr;
    for (std::size_t index = begin; index < std::min(end, pins.size()); ++index)
    {
        const auto& pin = pins[index];
        SCOPED_TRACE(pin.name);
        internal::IntegralWorkspace ints(f, BasisSet::Def2TZVPPD, pin.charge);
        ASSERT_EQ(ints.ERI.size(), 0u);
        ASSERT_EQ(ints.n_basis, pin.n);
        full.prepare(ints.view(), budget);
        lr.prepare(ints.view(), budget, false, pin.omega);
        ASSERT_EQ(full.cached(), budget > 0);
        ASSERT_EQ(lr.cached(), budget > 0);
        if (budget == 0)
        {
            EXPECT_EQ(full.cache_bytes(), 0u);
            EXPECT_EQ(lr.cache_bytes(), 0u);
        }
        RealMatrix pa = RealMatrix::from_shape({std::size_t(pin.n), std::size_t(pin.n)});
        RealMatrix pb = RealMatrix::from_shape({std::size_t(pin.n), std::size_t(pin.n)});
        std::copy(pin.pa.begin(), pin.pa.end(), pa.data());
        std::copy(pin.pb.begin(), pin.pb.end(), pb.data());
        RealMatrix total = pa + pb;
        RealMatrix j;
        RealMatrix ka;
        RealMatrix kb;
        RealMatrix la;
        RealMatrix lb;
        // Repeated, changed and restored densities exercise delta history and
        // scale changes; every output retains an independent oracle target.
        const std::vector<double> factors = history ? std::vector<double>{1.0, .8, 1.0} : std::vector<double>{1.0};
        for (double factor : factors)
        {
            RealMatrix pta = factor * pa;
            RealMatrix ptb = factor * pb;
            RealMatrix pt = factor * total;
            const internal::JKRequest q[] = {
                {&pt, &j, nullptr, 1, 0}, {&pta, nullptr, &ka, -.3, 1}, {&ptb, nullptr, &kb, .5, 2}};
            const internal::JKRequest l[] = {{&pta, nullptr, &la, factor, 1}, {&ptb, nullptr, &lb, 1, 2}};
            full.step(q);
            lr.step(l);
            expect_spin_pin(j, pin.j, factor);
            expect_spin_pin(ka, pin.ka, -.3 * factor);
            expect_spin_pin(kb, pin.kb, .5 * factor);
            expect_spin_pin(la, pin.la, factor * factor);
            expect_spin_pin(lb, pin.lb, factor);
        }
        // Reprepare after a genuine geometry change, then restore the pinned
        // geometry. Neither cached ERIs nor incremental output may survive it.
        if (geometry && &pin == &pins.back())
        {
            f.span(kAtom_x)[1] += .15;
            internal::IntegralWorkspace moved(f, BasisSet::Def2TZVPPD, pin.charge);
            full.prepare(moved.view(), budget);
            lr.prepare(moved.view(), budget, false, pin.omega);
            const internal::JKRequest q[] = {
                {&total, &j, nullptr, 1, 0}, {&pa, nullptr, &ka, 1, 1}, {&pb, nullptr, &kb, 1, 2}};
            const internal::JKRequest l[] = {{&pa, nullptr, &la, 1, 1}, {&pb, nullptr, &lb, 1, 2}};
            full.step(q);
            lr.step(l);
            double changed = 0;
            for (std::size_t i = 0; i < pin.j.size(); ++i)
                changed = std::max(changed, std::abs(j.data()[i] - pin.j[i]));
            EXPECT_GT(changed, 1e-6);
            full.prepare(ints.view(), budget);
            lr.prepare(ints.view(), budget, false, pin.omega);
            full.step(q);
            lr.step(l);
            expect_spin_pin(j, pin.j);
            expect_spin_pin(ka, pin.ka);
            expect_spin_pin(kb, pin.kb);
            expect_spin_pin(la, pin.la);
            expect_spin_pin(lb, pin.lb);
            f.span(kAtom_x)[1] -= .15;
        }
    }
}
} // namespace

TEST(GaussianJKSpinPins, CachedFullAndErf) { spin_pins(4000, spin_exchange::symmetric()); }
// Direct (uncached) engines recompute every ERI per step, so the two phases
// are separate tests to stay inside the per-test budget.
TEST(GaussianJKSpinPins, BoundedFullAndErfNeutralHistory)
{
    spin_pins(0, spin_exchange::symmetric(), 0, 2, true, false);
}
TEST(GaussianJKSpinPins, BoundedFullAndErfCationHistory)
{
    spin_pins(0, spin_exchange::symmetric(), 2, SIZE_MAX, true, false);
}
TEST(GaussianJKSpinPins, BoundedFullAndErfGeometryChange)
{
    const auto& pins = spin_exchange::symmetric();
    spin_pins(0, pins, pins.size() - 1, SIZE_MAX, false, true);
}

TEST(GaussianJKSpinPins, InvalidWorkspaceAndRequests)
{
    internal::ExactJK engine;
    RealMatrix p = xt::zeros<double>({2, 2});
    RealMatrix j;
    RealMatrix k;
    EXPECT_THROW(engine.compute(p, j, k), std::logic_error);
    auto f = water();
    internal::IntegralWorkspace ints(f, BasisSet::STO3G);
    EXPECT_THROW(engine.prepare(ints.view(), 0, false, NAN), std::invalid_argument);
    EXPECT_THROW(engine.prepare(ints.view(), 0, false, -0.3), std::invalid_argument);
    engine.prepare(ints.view(), 0);
    EXPECT_THROW(engine.compute(p, j, k), std::invalid_argument);
    const internal::JKRequest missing{};
    EXPECT_THROW(engine.compute(std::span(&missing, 1)), std::invalid_argument);
}

namespace
{
// Single private-engine contraction: no SCF or external program in CTest.
void check_wb97m_energy_exchange(bool restricted)
{
    const auto& pin = wb97m_exchange::pin(restricted);
    const auto* xyz = pin.coords_bohr.data();
    const auto* density = pin.density.data();
    cpu::Frame frame(3);
    auto z = frame.span(kAtom_atomic_number);
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto zz = frame.span(kAtom_z);
    for (int a = 0; a < 3; ++a)
    {
        z[a] = a == 0 ? 8 : 1;
        x[a] = xyz[std::ptrdiff_t{3} * a] * units::kBohrInAngstrom;
        y[a] = xyz[3 * a + 1] * units::kBohrInAngstrom;
        zz[a] = xyz[3 * a + 2] * units::kBohrInAngstrom;
    }
    frame.box = cpu::Box::cubic(20);
    internal::IntegralWorkspace ints(frame, BasisSet::Def2TZVPPD, restricted ? 0 : 1);
    const int n = ints.n_basis;
    ASSERT_EQ(2 * n * n, static_cast<int>(pin.density.size()));
    for (double omega : {0.0, 0.3})
    {
        const auto& ref = omega == 0 ? pin.full_k : pin.erf_k;
        internal::ExactJK engine;
        engine.prepare(ints.view(), 0, false, omega);
        RealMatrix pa = RealMatrix::from_shape({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
        RealMatrix pb = pa;
        RealMatrix ka;
        RealMatrix kb;
        std::copy_n(density, n * n, pa.data());
        std::copy_n(density + static_cast<std::ptrdiff_t>(n) * n, n * n, pb.data());
        const internal::JKRequest requests[] = {{&pa, nullptr, &ka, 1, 0}, {&pb, nullptr, &kb, 1, 1}};
        engine.compute(requests);
        double error = 0;
        for (int i = 0; i < n * n; ++i)
        {
            ASSERT_TRUE(std::isfinite(ka.data()[i]));
            ASSERT_TRUE(std::isfinite(kb.data()[i]));
            error = std::max({error, std::abs(ka.data()[i] - ref[i]), std::abs(kb.data()[i] - ref[n * n + i])});
        }
        ::testing::Test::RecordProperty(omega == 0 ? "full_k_max_abs_error" : "erf_k_max_abs_error",
                                        ::testing::PrintToString(error));
        EXPECT_LE(error, 1e-8) << "omega=" << omega;
    }
}
} // namespace
TEST(Wb97mEnergy, RestrictedFullAndErfSpinExchange) { check_wb97m_energy_exchange(true); }
TEST(Wb97mEnergy, UnrestrictedFullAndErfSpinExchange) { check_wb97m_energy_exchange(false); }

TEST(GaussianJKSpinPins, BoundedSignedNonsymmetricFullAndErf) { spin_pins(0, spin_exchange::nonsymmetric()); }

TEST(ExactJK, ComputeReusesOnlyScreenedQuartetsOfCurrentOperator)
{
    // Separated oxygen atoms leave a small shell triangle, while the dense
    // s8 tensor exceeds the budget. Exercise multiple tiles and shell widths.
    cpu::Frame f(24);
    for (int i = 0; i < 24; ++i)
    {
        f.span(kAtom_atomic_number)[i] = 8;
        f.span(kAtom_x)[i] = 30. * i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0.;
    }
    f.box = cpu::Box::cubic(800.);
    internal::IntegralWorkspace ints(f, BasisSet::Def2SVP);
    const int n = ints.n_basis;
    internal::ExactJK engine;
    internal::ExactJK streamed;
    for (double omega : {0., .3})
    {
        engine.prepare(ints.view(), 4096., false, omega);
        ASSERT_FALSE(engine.cached());
        EXPECT_GT(engine.cache_bytes(), 0u);
        EXPECT_LE(engine.cache_bytes(), .95 * 4096e6);
        streamed.prepare(ints.view(), 0., false, omega);
        RealMatrix p = xt::zeros<double>({n, n});
        p(0, 0) = 1.;
        RealMatrix j;
        RealMatrix k;
        RealMatrix jref;
        RealMatrix kref;
        internal::JKRequest request{&p, &j, &k};
        internal::ExactJK::Profile stats;
        engine.compute({&request, 1}, &stats);
        EXPECT_EQ(stats.reused, 0u);
        const auto first = stats.accepted;
        EXPECT_GT(first, 0u);
        for (int a = 0; a < n; ++a)
        {
            for (int b = 0; b < n; ++b)
                p(a, b) = std::sin(a + 2.1 * b + .2);
        }
        engine.compute({&request, 1}, &stats);
        EXPECT_EQ(stats.reused, first);
        EXPECT_GT(stats.accepted, first);
        streamed.compute(p, jref, kref);
        EXPECT_LT(xt::amax(xt::abs(j - jref))(), 2e-10);
        EXPECT_LT(xt::amax(xt::abs(k - kref))(), 2e-10);
        engine.prepare(ints.view(), 0., false, omega);
        EXPECT_EQ(engine.cache_bytes(), 0u);
    }
}

TEST(ExactJK, BlockedDirectLiteralAndScreeningControls)
{
    DirectThreads threads;
    // Literal rank-four contractions, equal-shell permutations, Cartesian
    // and spherical direct/cached switches, and separated shell screening.
    check(BasisSet::STO3G, true);
    // Tight and diffuse primitives in one shell span both sides of the product bound.
    check(BasisSet::Pople631G, true, 3.);
    check(BasisSet::Pople631G, false, 3.);
    check(BasisSet::Def2SVP, true, 30.);
}

TEST(ExactJK, BlockedDirectOutputTransitionsAndEmptyRequests)
{
    DirectThreads threads;
    auto f = water();
    internal::IntegralWorkspace ints(f, BasisSet::STO3G);
    internal::ExactJK engine;
    engine.prepare(ints.view(), 0, false, .3);
    const int n = ints.n_basis;
    RealMatrix p = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            p(i, j) = std::sin(i + 2.1 * j);
    }
    RealMatrix jref;
    RealMatrix kref;
    RealMatrix j;
    RealMatrix k;
    engine.compute(p, jref, kref);
    for (int mask : {1, 2, 3, 1, 3, 2, 3})
    {
        const RealMatrix previous_j = j;
        const RealMatrix previous_k = k;
        internal::JKRequest q{&p, mask & 1 ? &j : nullptr, mask & 2 ? &k : nullptr, -.7, 4};
        engine.step(std::span<const internal::JKRequest>(&q, 1));
        if (mask & 1)
        {
            EXPECT_LT(xt::amax(xt::abs(j - jref))(), 1e-10);
        }
        if (mask & 2)
        {
            EXPECT_LT(xt::amax(xt::abs(k + .7 * kref))(), 1e-10);
        }
        if (!(mask & 1))
        {
            EXPECT_EQ(j.shape(), previous_j.shape());
            if (j.size())
            {
                EXPECT_EQ(xt::amax(xt::abs(j - previous_j))(), 0.);
            }
        }
        if (!(mask & 2))
        {
            EXPECT_EQ(k.shape(), previous_k.shape());
            if (k.size())
            {
                EXPECT_EQ(xt::amax(xt::abs(k - previous_k))(), 0.);
            }
        }
    }
    // Arbitrary channel counts use the dynamic digestion path, including
    // multiple J outputs, signed densities and exchange scales above one.
    RealMatrix p2 = -.4 * p;
    RealMatrix p3 = 1.3 * p;
    RealMatrix j0;
    RealMatrix j1;
    RealMatrix k0;
    RealMatrix k1;
    RealMatrix k2;
    const internal::JKRequest many[] = {{&p, &j0, &k0, -2.1, 0}, {&p2, &j1, &k1, .3, 1}, {&p3, nullptr, &k2, .9, 2}};
    engine.compute(many);
    // An antisymmetric density cancels in J, including distinct shells.
    const RealMatrix skew = p - xt::transpose(p);
    RealMatrix zero_j;
    const internal::JKRequest cancel{&skew, &zero_j};
    engine.compute(std::span<const internal::JKRequest>(&cancel, 1));
    EXPECT_LT(xt::amax(xt::abs(zero_j))(), 1e-10);
    EXPECT_LT(xt::amax(xt::abs(j0 - jref))(), 1e-10);
    EXPECT_LT(xt::amax(xt::abs(j1 + .4 * jref))(), 1e-10);
    EXPECT_LT(xt::amax(xt::abs(k0 + 2.1 * kref))(), 1e-10);
    EXPECT_LT(xt::amax(xt::abs(k1 + .12 * kref))(), 1e-10);
    EXPECT_LT(xt::amax(xt::abs(k2 - 1.17 * kref))(), 1e-10);
    engine.compute({});
    internal::JKRequest none{&p};
    engine.compute(std::span<const internal::JKRequest>(&none, 1));
    const internal::JKRequest missing{nullptr, &j, &k, -.7, 4};
    EXPECT_THROW(engine.step(std::span<const internal::JKRequest>(&missing, 1)), std::invalid_argument);
    // Reused worker buffers must not retain contributions through zero work.
    p.fill(0.);
    engine.compute(p, j, k);
    EXPECT_EQ(xt::amax(xt::abs(j))(), 0.);
    EXPECT_EQ(xt::amax(xt::abs(k))(), 0.);
}

TEST(ExactJK, ComputeStreamsMultiplePanelsWithIndependentExchangeOrientations)
{
    DirectThreads threads;
    // One coincident unit-exponent s Gaussian per 32-AO block. Other centers
    // are far enough apart that distinct-center products vanish. All 28
    // block pairs survive, so 406 bucket tasks cross the 256-task boundary.
    constexpr int stride = 32;
    constexpr int n = 6 * stride + 1;
    internal::IntegralWorkspace ints;
    ints.n_basis = ints.n_basis_cart = n;
    ints.shell_data.assign(n, {1., native::phys_norm(1.)});
    for (int i = 0; i < n; ++i)
    {
        const auto* data = ints.shell_data[i].data();
        ints.shells.push_back({1, data, data + 1, {i % stride ? 40. * i : 0., 0., 0.}, 0, 0});
    }
    internal::ExactJK jk;
    jk.prepare(ints.view(), 0.);
    RealMatrix p = xt::zeros<double>({n, n});
    RealMatrix j;
    RealMatrix k;
    RealMatrix kt;
    RealMatrix scaled;
    for (int i = 0; i < n; i += stride)
    {
        for (int q = 0; q < n; q += stride)
            p(i, q) = 1.;
    }
    p(1, n - 2) = 1.;
    const RealMatrix pt = xt::transpose(p);
    const internal::JKRequest requests[] = {{&p, &j, &k}, {&pt, nullptr, &kt}, {&p, nullptr, &scaled, -.5}};
    internal::ExactJK::Profile profile;
    jk.compute(requests, &profile);
    EXPECT_EQ(profile.block_candidates, 406u);
    EXPECT_EQ(profile.block_accepted, 406u);
    // Normalized s densities at distance R interact as erf(R)/R,
    // with the R=0 limit 2/sqrt(pi). There are 7 x 7 coincident products.
    const double expected = 49. * 2. / std::sqrt(std::numbers::pi);
    for (int i = 0; i < n; i += stride)
    {
        for (int q = 0; q < n; q += stride)
        {
            EXPECT_NEAR(j(i, q), expected, 1e-11);
            EXPECT_NEAR(k(i, q), expected, 1e-11);
            EXPECT_NEAR(scaled(i, q), -.5 * expected, 1e-11);
        }
    }
    const double distant = 1. / (40. * (n - 3));
    EXPECT_NEAR(k(1, n - 2), distant, 1e-13);
    EXPECT_NEAR(kt(n - 2, 1), distant, 1e-13);
    EXPECT_DOUBLE_EQ(k(n - 2, 1), 0.);
    EXPECT_DOUBLE_EQ(kt(1, n - 2), 0.);
}
