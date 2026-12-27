/// @file tests/cpu/gpw/internal/test_kpoints.cpp
/// @brief Unit tests of cpu/gpw/internal/kpoints.h: k-point sampling, the
///        Bloch density stack, the batched cross-k Gaussian Fourier overlaps,
///        the complex Bloch-grid density / KS contractions, Bloch natural
///        orbitals, and the k-point DIIS extrapolator `KDiis`. No SCF.
///
/// The `IntegratePotentialKIsThreadIndependent` test asserts bitwise equality
/// across OpenMP widths; see thread_width_helpers.h for why `==` on doubles
/// is deliberate.

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

#include <omp.h>

#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"

#include "cpu/gpw/internal/thread_width_helpers.h"

using ATV::cpu::gpw::GridBasisFunction;
using ATV::cpu::gpw::GridPrimitive;
using ATV::cpu::gpw::internal::accumulate_bloch_density_stack;
using ATV::cpu::gpw::internal::build_fourier_overlap_links;
using ATV::cpu::gpw::internal::collocate_density_k;
using ATV::cpu::gpw::internal::CplxMatrix;
using ATV::cpu::gpw::internal::FourierOverlapLink;
using ATV::cpu::gpw::internal::integrate_potential_k;
using ATV::cpu::gpw::internal::KDiis;
using ATV::cpu::gpw::internal::KOrth;
using ATV::cpu::gpw::internal::KpointBasisGrid;
using ATV::cpu::gpw::internal::natural_orbitals_k;
using ATV::cpu::gpw::internal::sample_kpoints;

namespace thr = atv_test::gpw;

namespace {
using Cplx = std::complex<double>;
constexpr double two_pi = 6.283185307179586476925286766559;

// Closed s/s Gaussian characteristic function for a ket shifted by T.
Cplx ss_image(const GridPrimitive& a, const GridPrimitive& b, const double T[3],
              const std::array<double, 3>& q) {
    const double p = a.alpha + b.alpha, mu = a.alpha * b.alpha / p;
    double distance2 = 0.0, q2 = 0.0, phase = 0.0;
    for (int d = 0; d < 3; ++d) {
        const double ket = b.center[d] + T[d];
        const double displacement = a.center[d] - ket;
        distance2 += displacement * displacement;
        q2 += q[d] * q[d];
        phase += q[d] * (a.alpha * a.center[d] + b.alpha * ket) / p;
    }
    return a.coeff * b.coeff * std::pow(M_PI / p, 1.5)
           * std::exp(-mu * distance2 - q2 / (4.0 * p))
           * Cplx{std::cos(phase), -std::sin(phase)};
}

// Restore the calling test process's width even on an assertion failure.
struct OmpWidth {
    int saved = omp_get_max_threads();
    ~OmpWidth() { omp_set_num_threads(saved); }
    void set(int width) { omp_set_num_threads(width); }
};

/// @brief A sparse complex Bloch grid (most rows exactly zero), a Hermitian
///        density, a potential, and the independent dense results
///        rho = wk χ^T P conj(χ) and V_uv = Σ_g weight V(g) conj(χ_u(g)) χ_v(g).
///
/// Values are binary fractions so this small algebra also admits exact
/// equality across alternative chunk groupings.
struct SparseBlochGridCase {
    KpointBasisGrid grid;
    CplxMatrix P;
    std::vector<double> potential;
    std::vector<double> initial;
    double wk = 0.25;
    std::vector<double> expected_rho;
    CplxMatrix expected_V;

    SparseBlochGridCase() {
        grid.nb = 4;
        grid.npts = 257; // most grid rows are exactly zero
        grid.weight = 0.125;
        grid.chi.assign(1, std::vector<Cplx>(grid.npts * grid.nb));
        for (long g = 0; g < grid.npts; ++g) {
            Cplx* v = grid.chi[0].data() + g * grid.nb;
            if (g % 17 == 0) {
                v[0] = {0.5, 0.25};
                v[2] = {-0.25, 0.75};
            }
            if (g % 31 == 0) {
                v[1] = {0.25, -0.5};
                v[3] = {0.125, 0.375};
            }
        }
        P = CplxMatrix{{Cplx(1.5), Cplx(.125, .25), Cplx(-.0625, .125),
                        Cplx(.125, -.0625)},
                       {Cplx(.125, -.25), Cplx(.75), Cplx(.125, -.125),
                        Cplx(-.0625, .125)},
                       {Cplx(-.0625, -.125), Cplx(.125, .125), Cplx(1.25),
                        Cplx(.0625, .125)},
                       {Cplx(.125, .0625), Cplx(-.0625, -.125),
                        Cplx(.0625, -.125), Cplx(.5)}};
        potential.resize(grid.npts);
        initial.resize(grid.npts);
        for (long g = 0; g < grid.npts; ++g) {
            potential[g] =
                g % 11 == 0 ? 0.0 : (static_cast<int>(g % 9) - 4) / 16.0;
            initial[g] = (g % 7) / 8.0;
        }
        expected_rho = initial;
        expected_V = xt::zeros<Cplx>({4, 4});
        for (long g = 0; g < grid.npts; ++g) {
            const Cplx* v = grid.chi[0].data() + g * grid.nb;
            Cplx density{0, 0};
            for (int u = 0; u < grid.nb; ++u)
                for (int t = 0; t < grid.nb; ++t)
                    density += v[u] * P(u, t) * std::conj(v[t]);
            expected_rho[g] += wk * density.real();
            for (int u = 0; u < grid.nb; ++u)
                for (int t = 0; t < grid.nb; ++t)
                    expected_V(u, t) +=
                        grid.weight * potential[g] * std::conj(v[u]) * v[t];
        }
    }
};

/// @brief A 2-function, 7-point Bloch grid whose only support is one tiny
///        (1e-12) value; it must not become an epsilon screen.
KpointBasisGrid tiny_support_grid() {
    KpointBasisGrid grid;
    grid.nb = 2;
    grid.npts = 7;
    grid.weight = 0.5;
    grid.chi.assign(1, std::vector<Cplx>(14));
    grid.chi[0][3 * 2 + 1] = {1e-12, 0.0};
    return grid;
}

} // namespace

TEST(Kpoints, FillMetallicUsesOneChemicalPotentialForBothSpins) {
    const double d = std::log(3.);
    const std::vector<std::vector<double>> a{{-d}, {d, 0}, {7}},
        b{{d}, {-d, 0}, {-7}};
    const std::array weights{.25, .75, 0.};
    double mu, count, entropy;
    const auto [fa, fb] = ATV::cpu::gpw::internal::fill_metallic(
        a, b, weights, 1.75, 1, ATV::electronic::Smearing::fermi_dirac, 1, mu,
        count, entropy);
    EXPECT_NEAR(mu, 0, 2e-10);
    EXPECT_NEAR(count, 1.75, 1.1e-10);
    EXPECT_NEAR(.25 * fa.at(0).at(0) + .75 * (fa.at(1).at(0) + fa.at(1).at(1)),
                .75, 1e-10);
    EXPECT_NEAR(.25 * fb.at(0).at(0) + .75 * (fb.at(1).at(0) + fb.at(1).at(1)),
                1, 1e-10);
    EXPECT_NEAR(entropy, 2 * (std::log(4.) - .75 * d) + 1.5 * std::log(2.),
                1e-10);
}

TEST(Kpoints, FillMetallicPreservesSignedRestrictedOccupations) {
    const std::vector<std::vector<double>> levels{{-1, 1}};
    const std::array weights{1.};
    double mu, count, entropy;
    const auto [f, beta] = ATV::cpu::gpw::internal::fill_metallic(
        levels, {}, weights, 2, 1, ATV::electronic::Smearing::methfessel_paxton,
        1, mu, count, entropy);
    const double tail =
        std::erfc(1.) - std::exp(-1.) / std::sqrt(std::acos(-1.));
    EXPECT_TRUE(beta.empty());
    EXPECT_NEAR(f.at(0).at(0), 2 - tail, 1e-12);
    EXPECT_NEAR(f.at(0).at(1), tail, 1e-12);
    EXPECT_NEAR(entropy, -std::exp(-1.) / std::sqrt(std::acos(-1.)), 1e-12);
}

TEST(Kpoints, FillMetallicRejectsMissingSpinSpectrum) {
    const std::vector<std::vector<double>> levels{{-1, 1}, {0}};
    const std::array weights{.25, .75};
    double mu, count, entropy;
    EXPECT_THROW(ATV::cpu::gpw::internal::fill_metallic(
                     levels, std::span(levels).first(1), weights, 2, 1,
                     ATV::electronic::Smearing::fermi_dirac, 1, mu, count,
                     entropy),
                 std::invalid_argument);
}

TEST(Kpoints, EnergyWeightedFromFracKeepsSignedBandsAtReducedRank) {
    // Two complex columns in three AO rows. Their weights are 3/4 and
    // -1/2. The off-diagonal imaginary part changes sign on conjugation.
    const double h = std::sqrt(.5);
    const CplxMatrix C{
        {Cplx(h, 0), Cplx(0, h)}, {Cplx(0, h), Cplx(h, 0)}, {Cplx{}, Cplx{}}};
    const auto W = ATV::cpu::gpw::internal::energy_weighted_from_frac(
        C, {.6, 2}, {1.25, -.25});
    const CplxMatrix expected{{Cplx(.125, 0), Cplx(0, -.625), Cplx{}},
                              {Cplx(0, .625), Cplx(.125, 0), Cplx{}},
                              {Cplx{}, Cplx{}, Cplx{}}};
    ASSERT_EQ(W.shape(), expected.shape());
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            EXPECT_NEAR(std::abs(W(i, j) - expected(i, j)), 0, 1e-15);
}

TEST(Kpoints, AddLocalKFoldsBothGaussianImagesWithConjugatePhases) {
    using namespace ATV::cpu::gpw::internal;
    const double L[3] = {20, 20, 20};
    GridPrimitive a{1.0}, b{1.0, {20, 0, 0}};
    GpwAtom atom;
    atom.rloc = 0.5;
    atom.cloc = {-2, 1};
    const std::vector<KPoint> kpts = {{{0.25, 0, 0}, 0.5},
                                      {{-0.25, 0, 0}, 0.5}};
    std::vector<CplxMatrix> v(2, CplxMatrix(xt::zeros<Cplx>({2, 2})));
    add_local_k(v, {{a}, {b}}, {atom}, L, kpts, 1e-7);
    // V = (-2 + 4 r²) exp(-2 r²), both AOs reduce to exp(-r²).
    const double exact = (-2 + 4 * 3. / 8) * std::pow(M_PI / 4, 1.5);
    EXPECT_NEAR(v[0](0, 0).real(), exact, 1e-14);
    EXPECT_NEAR(std::abs(v[0](0, 1) - Cplx(0, -exact)), 0, 1e-14);
    EXPECT_EQ(v[0](1, 0), std::conj(v[0](0, 1)));
    EXPECT_EQ(v[1](0, 1), std::conj(v[0](0, 1)));
}

TEST(Kpoints, BuildOverlapKineticKScreensPrimitivePairsBeforeContraction) {
    using namespace ATV::cpu::gpw::internal;
    const double L[3] = {20, 20, 20};
    const int m[3] = {0, 0, 0};
    const std::vector<KPoint> kpts = {{{0, 0, 0}, 1}};
    const GridPrimitive a{1}, b{1, {4, 0, 0}}, tight{4, {4, 0, 0}};
    std::vector<CplxMatrix> s, t;
    // At EPS_PGF_ORB=exp(-5), radii sqrt(5) and sqrt(5)/2
    // admit a-b and exclude a-tight at distance 4.
    build_overlap_kinetic_k({{a}, {b, tight}}, {4, 4}, L, m, 1e-12, kpts, s, t,
                            std::exp(-10.));
    const double exact = std::pow(M_PI / 2, 1.5) * std::exp(-8.);
    EXPECT_NEAR(s[0](0, 1).real(), exact, 1e-15);
    EXPECT_NEAR(t[0](0, 1).real(), (1.5 - 8) * exact, 1e-15);
}

TEST(Kpoints, AddNonlocalKbKForcesMatchesNormalizedGaussianGradientAtGamma) {
    namespace gpw = ATV::cpu::gpw::internal;
    // Unit coupling between normalized s Gaussians of exponent 1 gives
    // E = |<s_A|s_B>|² = exp(-R²), hence F_B = 2R exp(-R²).
    gpw::GpwAtom a, b;
    a.nonlocal.push_back({0, 1 / std::sqrt(2.0), 1, {1.0}});
    b.pos[0] = 1;
    GridPrimitive s{1, {1, 0, 0}, {0, 0, 0}, std::pow(2 / M_PI, 0.75)};
    b.basis = {{s}};
    const gpw::GpwGeometry geometry({a, b}, {20, 20, 20}, 5, 1e-10, true,
                                    gpw::GpwGridTables::none);
    std::vector<std::array<GridBasisFunction, 3>> derivatives(1);
    for (int axis = 0; axis < 3; ++axis) {
        auto d = s;
        d.l[axis] = 1;
        d.coeff *= 2;
        derivatives[0][axis].push_back(d);
    }
    const ATV::cpu::linalg::RealMatrix density = xt::ones<double>({1, 1});
    std::vector<std::array<double, 3>> force(2);
    gpw::add_nonlocal_kb_k_forces(geometry, derivatives, std::array{1},
                                  std::span(&density, 1), 1e-12, force);
    EXPECT_NEAR(force[1][0], 2 * std::exp(-1.0), 1e-13);
    EXPECT_DOUBLE_EQ(force[1][1], 0);
    EXPECT_DOUBLE_EQ(force[1][2], 0);
    EXPECT_DOUBLE_EQ(force[0][0], -force[1][0]);
}

// ── sample_kpoints ────────────────────────────────────────────────────────

TEST(Kpoints, SampleKpointsPreservesExplicitOrderAndWeights) {
    const int mesh[3] = {1, 1, 2};
    const std::array<std::array<double, 3>, 2> points{
        {{0, 0, 0.25}, {0, 0, -0.25}}};
    const std::array<double, 2> weights{0.3, 0.7};
    const auto explicit_points = sample_kpoints(mesh, true, points, weights);
    ASSERT_EQ(explicit_points.size(), 2u);
    for (std::size_t i = 0; i < points.size(); ++i) {
        EXPECT_EQ(explicit_points[i].frac[2], points[i][2]);
        EXPECT_EQ(explicit_points[i].weight, weights[i]);
    }
}

TEST(Kpoints, SampleKpointsSamplesMeshWithoutExplicitPoints) {
    const int mesh[3] = {1, 1, 2};
    EXPECT_EQ(sample_kpoints(mesh, true, {}, {}).size(), 1u);
    EXPECT_EQ(sample_kpoints(mesh, false, {}, {}).size(), 2u);
}

TEST(Kpoints, SampleKpointsRejectsInvalidExplicitWeights) {
    const int mesh[3] = {1, 1, 2};
    const std::array<std::array<double, 3>, 2> points{
        {{0, 0, 0.25}, {0, 0, -0.25}}};
    EXPECT_THROW(sample_kpoints(mesh, false, points, std::array{0.3, -0.3}),
                 std::invalid_argument);
}

TEST(Kpoints, SampleKpointsCentersEvenAxesOnGammaAndKeepsOddAxes) {
    const int mesh[3] = {2, 1, 3};
    const auto full = sample_kpoints(mesh, false, {}, {}, true);
    ASSERT_EQ(full.size(), 6u);
    for (std::size_t i = 0; i < full.size(); ++i) {
        EXPECT_DOUBLE_EQ(full[i].frac[0], i < 3 ? 0.0 : 0.5);
        EXPECT_DOUBLE_EQ(full[i].frac[1], 0);
        EXPECT_DOUBLE_EQ(full[i].frac[2], (static_cast<int>(i % 3) - 1) / 3.0);
        EXPECT_DOUBLE_EQ(full[i].weight, 1.0 / 6);
    }
    const auto standard = sample_kpoints(mesh, false, {}, {});
    EXPECT_DOUBLE_EQ(standard.front().frac[0], -0.25);
    EXPECT_DOUBLE_EQ(standard.back().frac[0], 0.25);
}

TEST(Kpoints, SampleKpointsKeepsGammaAndZoneBoundaryWeightsUnderTimeReversal) {
    const int mesh[3] = {1, 1, 4};
    const auto folded = sample_kpoints(mesh, true, {}, {}, true);
    ASSERT_EQ(folded.size(), 3u);
    for (const auto& k : folded)
        EXPECT_DOUBLE_EQ(k.weight, std::abs(k.frac[2]) == 0.25 ? 0.5 : 0.25);
    EXPECT_DOUBLE_EQ(folded[0].frac[2], -0.25);
    EXPECT_DOUBLE_EQ(folded[1].frac[2], 0);
    EXPECT_DOUBLE_EQ(folded[2].frac[2], 0.5);
}

TEST(Kpoints, SampleKpointsRejectsCenteringOfExplicitPoints) {
    const int mesh[3] = {1, 1, 1};
    const std::array<std::array<double, 3>, 1> points{{{0.25, 0, 0}}};
    EXPECT_THROW(sample_kpoints(mesh, false, points, std::array{1.0}, true),
                 std::invalid_argument);
}

TEST(Kpoints, SampleKpointsNormalizesExplicitWeightsByTheirTotal) {
    const int mesh[3] = {1, 1, 1};
    const std::array<std::array<double, 3>, 2> points{{{0, 0, 0}, {0, 0, 0.5}}};
    const double large = std::numeric_limits<double>::max();
    for (const auto weights : {std::array{1.0, 3.0}, std::array{0.25, 0.75},
                               std::array{large / 3, large}}) {
        const auto sampled = sample_kpoints(mesh, false, points, weights);
        ASSERT_EQ(sampled.size(), 2u);
        EXPECT_DOUBLE_EQ(sampled[0].weight, 0.25);
        EXPECT_DOUBLE_EQ(sampled[1].weight, 0.75);
        EXPECT_DOUBLE_EQ(sampled[1].frac[2], 0.5);
    }
    EXPECT_THROW(sample_kpoints(
                     mesh, false, points,
                     std::array{std::numeric_limits<double>::infinity(), 1.0}),
                 std::invalid_argument);
}

TEST(Kpoints, SampleKpointsKeepsPointsWithZeroAndSignedWeights) {
    const int mesh[3] = {1, 1, 1};
    const std::array<std::array<double, 3>, 2> points{{{0, 0, 0}, {0, 0, 0.5}}};
    for (const auto weights : {std::array{0.0, 1.0}, std::array{-1.0, 3.0},
                               std::array{-2.0, -6.0}}) {
        const auto sampled = sample_kpoints(mesh, false, points, weights);
        ASSERT_EQ(sampled.size(), points.size());
        for (std::size_t i = 0; i < points.size(); ++i) {
            EXPECT_DOUBLE_EQ(sampled[i].frac[2], points[i][2]);
            EXPECT_DOUBLE_EQ(sampled[i].weight,
                             weights[i] / (weights[0] + weights[1]));
        }
    }
    EXPECT_THROW(sample_kpoints(mesh, false, points, std::array{0.0, 0.0}),
                 std::invalid_argument);
    EXPECT_THROW(sample_kpoints(mesh, false, points, std::array{-1.0, 1.0}),
                 std::invalid_argument);
}

// ── accumulate_bloch_density_stack ────────────────────────────────────────

TEST(Kpoints,
     AccumulateBlochDensityStackAppliesComplexPhaseAndTimeReversalWeights) {
    CplxMatrix P = {{Cplx(2), Cplx(0, 1)}, {Cplx(0, -1), Cplx(4)}};
    std::vector<std::vector<double>> D(2, std::vector<double>(4, 0));
    const std::vector<Cplx> phases{{1, 0}, {0, -1}};
    accumulate_bloch_density_stack(P, 0.25, phases, D);
    EXPECT_DOUBLE_EQ(D[0][0], 0.5);
    EXPECT_DOUBLE_EQ(D[0][3], 1.0);
    EXPECT_DOUBLE_EQ(D[1][1], 0.25); // Re(i * -i) / 4
    EXPECT_DOUBLE_EQ(D[1][2], -0.25);

    // P(-k)=conj(P(k)), phase(-k)=conj(phase(k)); unequal weights still
    // preserve the same physical real density, including off-diagonal signs.
    P(0, 1) = Cplx(0, -1);
    P(1, 0) = Cplx(0, 1);
    const std::vector<Cplx> conjugate{{1, 0}, {0, 1}};
    accumulate_bloch_density_stack(P, 0.75, conjugate, D);
    const std::vector<std::vector<double>> expected{{2, 0, 0, 4},
                                                    {0, 1, -1, 0}};
    EXPECT_EQ(D, expected);
}

TEST(Kpoints, AccumulateBlochDensityStackRejectsBadShapesBeforeMutation) {
    const CplxMatrix P = {{Cplx(2), Cplx(0)}, {Cplx(0), Cplx(4)}};
    const std::vector<Cplx> phases{{1, 0}, {0, -1}};
    std::vector<std::vector<double>> D{{7, 8, 9, 10}, {1, 2, 3}};
    const auto before = D;
    EXPECT_THROW(accumulate_bloch_density_stack(P, 1, phases, D),
                 std::invalid_argument);
    EXPECT_EQ(D, before);
}

// ── build_fourier_overlap_links ───────────────────────────────────────────

TEST(Kpoints, BuildFourierOverlapLinksMatchesAnalyticImageSums) {
    const std::vector<GridBasisFunction> basis{
        {{0.7, {0.2, -0.1, 0.3}, {0, 0, 0}, 0.8},
         {1.4, {0.2, -0.1, 0.3}, {0, 0, 0}, -0.2}},
        {{0.9, {-0.4, 0.3, 0.1}, {0, 0, 0}, 0.6},
         {1.8, {-0.4, 0.3, 0.1}, {0, 0, 0}, 0.3}}};
    const double L[3] = {2.8, 3.4, 4.1};
    const int m[3] = {1, 1, 1};
    const std::vector<double> radii{20.0, 20.0};
    const std::array<double, 3> q{0.37, -0.24, 0.19};
    const std::array<double, 3> near_q{0.370000001, -0.24, 0.19};
    const std::array<double, 3> opposite{-q[0], -q[1], -q[2]};
    // Nonadjacent equal q groups, distinct ket phases, a nearby q that must
    // never be merged by a tolerance, opposite q, and the ordinary q=0 limit.
    const std::vector<FourierOverlapLink> links{
        {{0.0, 0.0, 0.0}, q},
        {{0.25, -0.3, 0.1}, opposite},
        {{-0.25, 0.2, -0.4}, q},
        {{0.1, 0.2, 0.3}, near_q},
        {{-0.15, 0.3, -0.25}, opposite},
        {{0.125, -0.2, 0.4}, q},
        {{0.125, -0.2, 0.4}, {0, 0, 0}}};
    const auto batch =
        build_fourier_overlap_links(basis, radii, L, m, 0.0, links);
    ASSERT_EQ(batch.size(), links.size());
    for (std::size_t link = 0; link < links.size(); ++link) {
        ASSERT_EQ(batch[link].size(), 4u);
        const auto single = build_fourier_overlap_links(
            basis, radii, L, m, 0.0,
            std::span<const FourierOverlapLink>(&links[link], 1));
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                Cplx want{0, 0};
                for (int tx = -1; tx <= 1; ++tx)
                    for (int ty = -1; ty <= 1; ++ty)
                        for (int tz = -1; tz <= 1; ++tz) {
                            const double T[3] = {tx * L[0], ty * L[1],
                                                 tz * L[2]};
                            const auto& k = links[link].ket_frac;
                            const double angle =
                                two_pi * (k[0] * tx + k[1] * ty + k[2] * tz);
                            const Cplx bloch{std::cos(angle), std::sin(angle)};
                            for (const auto& a : basis[i])
                                for (const auto& b : basis[j])
                                    want +=
                                        bloch
                                        * ss_image(a, b, T, links[link].q_bohr);
                        }
                const std::size_t index = static_cast<std::size_t>(2 * i + j);
                EXPECT_NEAR(std::abs(batch[link][index] - want), 0.0, 2e-13)
                    << "link " << link << " element " << index;
                // Supplementary split-vs-batch identity; the absolute oracle
                // remains the closed characteristic-function image sum above.
                EXPECT_EQ(batch[link][index], single[0][index]);
            }
    }
}

TEST(Kpoints,
     BuildFourierOverlapLinksIsCovariantUnderTranslationAndConjugation) {
    std::vector<GridBasisFunction> basis{
        {{0.7, {0.2, -0.1, 0.3}, {1, 0, 0}, 0.8}},
        {{0.9, {-0.4, 0.3, 0.1}, {2, 0, 0}, 0.6},
         {0.9, {-0.4, 0.3, 0.1}, {0, 2, 0}, -0.6}}};
    const double L[3] = {2.8, 3.4, 4.1};
    const int m[3] = {1, 1, 0};
    const std::vector<double> radii{20.0, 20.0};
    const std::array<double, 3> q{0.37, -0.24, 0.19};
    const std::vector<FourierOverlapLink> links{
        {{0.25, -0.3, 0.1}, q},
        {{-0.15, 0.2, -0.4}, q},
        {{-0.25, 0.3, -0.1}, {-q[0], -q[1], -q[2]}}};
    const auto original =
        build_fourier_overlap_links(basis, radii, L, m, 0.0, links);
    const double shift[3] = {0.13, -0.27, 0.19};
    for (auto& function : basis)
        for (auto& primitive : function)
            for (int d = 0; d < 3; ++d)
                primitive.center[d] += shift[d];
    const auto translated =
        build_fourier_overlap_links(basis, radii, L, m, 0.0, links);
    for (std::size_t link = 0; link < links.size(); ++link) {
        double angle = 0;
        for (int d = 0; d < 3; ++d)
            angle += links[link].q_bohr[d] * shift[d];
        const Cplx factor{std::cos(angle), -std::sin(angle)};
        for (std::size_t entry = 0; entry < 4; ++entry)
            EXPECT_NEAR(std::abs(translated[link][entry]
                                 - factor * original[link][entry]),
                        0.0, 2e-13);
    }
    for (std::size_t entry = 0; entry < 4; ++entry)
        EXPECT_NEAR(
            std::abs(original[2][entry] - std::conj(original[0][entry])), 0.0,
            2e-13);
}

TEST(Kpoints,
     BuildFourierOverlapLinksPropagatesInvalidDomainAndWorkerExceptions) {
    std::vector<GridBasisFunction> basis{{{0.7, {0, 0, 0}, {0, 0, 0}, 1.0}}};
    const double L[3] = {2.8, 3.4, 4.1};
    const int m[3] = {0, 0, 0};
    const std::vector<FourierOverlapLink> links{
        {{0.25, 0, 0}, {0.2, 0.1, -0.3}}};
    EXPECT_THROW(build_fourier_overlap_links(basis, {}, L, m, 0.0, links),
                 std::invalid_argument);
    auto invalid = links;
    invalid[0].q_bohr[1] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(build_fourier_overlap_links(basis, {20.0}, L, m, 0.0, invalid),
                 std::invalid_argument);
    // A primitive-domain error originates on an AO-row worker, and must be
    // rethrown on the caller thread rather than terminating an OpenMP region.
    basis[0][0].alpha = -0.7;
    EXPECT_THROW(build_fourier_overlap_links(basis, {20.0}, L, m, 0.0, links),
                 std::invalid_argument);
}

// ── collocate_density_k / integrate_potential_k ───────────────────────────

TEST(Kpoints, CollocateDensityKMatchesDenseAlgebraAtOneAndEightThreads) {
    OmpWidth width;
    const SparseBlochGridCase c;
    width.set(1);
    auto rho_one = c.initial;
    collocate_density_k(c.grid, 0, c.P, c.wk, rho_one);
    width.set(8);
    auto rho_eight = c.initial;
    collocate_density_k(c.grid, 0, c.P, c.wk, rho_eight);
    for (long g = 0; g < c.grid.npts; ++g) {
        EXPECT_NEAR(rho_one[g], c.expected_rho[g], 2e-14) << "grid point " << g;
        EXPECT_DOUBLE_EQ(rho_one[g], rho_eight[g]) << "grid point " << g;
    }
}

TEST(Kpoints, IntegratePotentialKMatchesDenseAlgebraAtOneAndEightThreads) {
    OmpWidth width;
    const SparseBlochGridCase c;
    width.set(1);
    const auto V_one = integrate_potential_k(c.grid, 0, c.potential);
    width.set(8);
    const auto V_eight = integrate_potential_k(c.grid, 0, c.potential);
    for (int u = 0; u < c.grid.nb; ++u)
        for (int t = 0; t < c.grid.nb; ++t) {
            EXPECT_NEAR(std::abs(V_one(u, t) - c.expected_V(u, t)), 0.0, 2e-14);
            EXPECT_EQ(V_one(u, t), V_eight(u, t));
        }
}

TEST(Kpoints, CollocateDensityKKeepsTinySupportAndSkipsZeroWeight) {
    const KpointBasisGrid grid = tiny_support_grid();
    const CplxMatrix P = {{Cplx(1), Cplx(0)}, {Cplx(0), Cplx(1)}};
    std::vector<double> rho(7, 0.0);
    collocate_density_k(grid, 0, P, 1.0, rho);
    EXPECT_GT(rho[3], 0.0);
    EXPECT_NEAR(rho[3], 1e-24, 2e-39);
    for (int g = 0; g < 7; ++g)
        if (g != 3)
            EXPECT_DOUBLE_EQ(rho[g], 0.0);
    const auto before = rho;
    collocate_density_k(grid, 0, P, 0.0, rho);
    EXPECT_EQ(rho, before);
}

TEST(Kpoints, IntegratePotentialKKeepsTinySupportAndExactZeros) {
    KpointBasisGrid grid = tiny_support_grid();
    std::vector<double> potential(7, 0.0);
    auto V = integrate_potential_k(grid, 0, potential);
    for (const auto x : V)
        EXPECT_EQ(x, Cplx(0));
    potential[3] = 2.0;
    V = integrate_potential_k(grid, 0, potential);
    EXPECT_GT(V(1, 1).real(), 0.0);
    EXPECT_NEAR(V(1, 1).real(), 1e-24, 2e-39);
    EXPECT_DOUBLE_EQ(V(1, 1).imag(), 0.0);
    EXPECT_EQ(V(0, 0), Cplx(0));
    EXPECT_EQ(V(0, 1), Cplx(0));
    EXPECT_EQ(V(1, 0), Cplx(0));
    grid.weight = 0;
    V = integrate_potential_k(grid, 0, potential);
    for (const auto x : V)
        EXPECT_EQ(x, Cplx(0));
}

// The multi-k KS block (the GW / k-point path) on a real Bloch basis grid,
// bitwise at every width.
TEST(Kpoints, IntegratePotentialKIsThreadIndependent) {
    const ATV::cpu::gpw::UniformGrid grid = thr::cube_grid(24);
    const std::vector<GridBasisFunction> basis = thr::lattice_basis();
    std::vector<ATV::cpu::gpw::internal::KPoint> kpts(1);
    kpts[0].frac[0] = 0.25;
    kpts[0].frac[1] = 0.0;
    kpts[0].frac[2] = 0.0;
    kpts[0].weight = 1.0;
    const std::vector<double> V_r = thr::pseudo_field(grid);

    const KpointBasisGrid kbg =
        ATV::cpu::gpw::internal::build_kpoint_basis_grid(grid, basis, kpts,
                                                         1e-10);
    const CplxMatrix ref = integrate_potential_k(kbg, 0, V_r);

    for (int w : thr::kWidths) {
        thr::set_width(w);
        const CplxMatrix got = integrate_potential_k(kbg, 0, V_r);
        ASSERT_EQ(got.shape(0), ref.shape(0)) << "thread count " << w;
        for (std::size_t u = 0; u < ref.shape(0); ++u)
            for (std::size_t t = 0; t < ref.shape(1); ++t)
                ASSERT_EQ(got(u, t), ref(u, t))
                    << "thread count " << w << " at (" << u << "," << t << ")";
    }
    thr::set_width(1);
}

TEST(KOrth, ConstructorRejectsEmptyRetainedSubspace) {
    const CplxMatrix overlap = xt::zeros<Cplx>({2, 2});
    EXPECT_THROW(KOrth(overlap, 1e-10), std::runtime_error);
}

TEST(Kpoints, DiagonalizeKOrdersComplexSpectrumAfterRankTruncation) {
    CplxMatrix overlap = xt::zeros<Cplx>({3, 3});
    overlap(0, 0) = 1;
    overlap(1, 1) = 4;
    overlap(2, 2) = 1e-12;
    CplxMatrix h = xt::zeros<Cplx>({3, 3});
    h(0, 1) = Cplx(0, 2);
    h(1, 0) = std::conj(h(0, 1));
    h(2, 2) = -10;
    const auto [eps, c] =
        ATV::cpu::gpw::internal::diagonalize_k(h, KOrth(overlap, 1e-10));
    ASSERT_EQ(eps.size(), 2u);
    EXPECT_NEAR(eps[0], -1, 1e-12);
    EXPECT_NEAR(eps[1], 1, 1e-12);
    for (int i = 0; i < 2; ++i) {
        EXPECT_NEAR(std::abs(c(2, i)), 0, 1e-12);
        EXPECT_NEAR(std::abs(h(0, 1) * c(1, i) - eps[i] * c(0, i)), 0, 1e-12);
    }
}

// ── natural_orbitals_k ────────────────────────────────────────────────────

// [Contract] P = C C† of two S-orthonormal Bloch orbitals in a non-orthogonal
// Hermitian basis has occupations {0, 1, 1}; the two most occupied natural
// orbitals rebuild P.
TEST(Kpoints, NaturalOrbitalsKRecoverDensityInNonOrthogonalBasis) {
    const CplxMatrix S{{Cplx(1.0, 0.0), Cplx(0.3, 0.2), Cplx(0.1, 0.0)},
                       {Cplx(0.3, -0.2), Cplx(1.0, 0.0), Cplx(0.0, 0.25)},
                       {Cplx(0.1, 0.0), Cplx(0.0, -0.25), Cplx(1.0, 0.0)}};
    const CplxMatrix V{{Cplx(1.0, 0.0), Cplx(0.0, 0.0)},
                       {Cplx(0.5, 0.1), Cplx(1.0, 0.0)},
                       {Cplx(0.0, 0.0), Cplx(0.3, -0.2)}};
    const CplxMatrix C = ATV::cpu::linalg::lowdin_orthonormalize_k(V, S);
    CplxMatrix P = xt::zeros<Cplx>({std::size_t(3), std::size_t(3)});
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t o = 0; o < 2; ++o)
                P(i, j) += C(i, o) * std::conj(C(j, o));

    const KOrth orth(S, 1e-10);
    auto [occ, nat] = natural_orbitals_k(P, S, orth);
    ASSERT_EQ(occ.size(), std::size_t(3));
    EXPECT_NEAR(occ[0], 0.0, 1e-12);
    EXPECT_NEAR(occ[1], 1.0, 1e-12);
    EXPECT_NEAR(occ[2], 1.0, 1e-12);

    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) {
            Cplx pij(0.0, 0.0);
            for (std::size_t o = 1; o < 3; ++o)
                pij += nat(i, o) * std::conj(nat(j, o));
            EXPECT_NEAR(std::abs(pij - P(i, j)), 0.0, 1e-12)
                << "P mismatch at (" << i << "," << j << ")";
        }
}

// ── KDiis ─────────────────────────────────────────────────────────────────

TEST(KDiis, ConstructorRejectsNonPositiveHistoryDepth) {
    EXPECT_THROW((KDiis(0, {1.0})), std::invalid_argument);
    EXPECT_THROW((KDiis(-1, {1.0})), std::invalid_argument);
}

// The cross-owner residual reduction runs only through the explicit reducer,
// and it changes the extrapolation coefficients.
TEST(KDiis, StepReducesResidualBlockThroughExplicitReducer) {
    int reductions = 0;
    KDiis local(2, {1.0});
    KDiis distributed(2, {1.0}, [&](double* block, int count) {
        ++reductions;
        ASSERT_EQ(count, 4); // residual block only, no constraint row
        EXPECT_DOUBLE_EQ(block[0], 4.0);
        EXPECT_DOUBLE_EQ(block[3], 1.0);
        block[3] += 3.0; // another owner's independent residual contribution
    });
    const CplxMatrix h1 = {{1.0, 0.0}, {0.0, 2.0}};
    const CplxMatrix h2 = {{3.0, 0.0}, {0.0, 4.0}};
    const CplxMatrix e1 = {{2.0, 0.0}, {0.0, 0.0}};
    const CplxMatrix e2 = {{0.0, 0.0}, {0.0, 1.0}};
    local.step({h1}, {e1});
    distributed.step({h1}, {e1});
    EXPECT_EQ(reductions, 0);
    const auto a = local.step({h2}, {e2});
    const auto b = distributed.step({h2}, {e2});
    EXPECT_EQ(reductions, 1);
    EXPECT_NEAR(a[0](0, 0).real(), 2.6, 1e-14);
    EXPECT_NEAR(b[0](0, 0).real(), 2.0, 1e-14);
}

TEST(KDiis, StepKeepsResidualMetricNonnegativeForSignedWeights) {
    const CplxMatrix zero = xt::zeros<std::complex<double>>({1, 1});
    const CplxMatrix one = xt::ones<std::complex<double>>({1, 1});
    const CplxMatrix four = 4.0 * one;
    KDiis diis(2, {-0.5, 1.5});

    // Minimize 0.5 c1² + 1.5 c2² with c1+c2=1: c2=1/4.
    diis.step({zero, zero}, {one, zero});
    const auto mixed = diis.step({four, four}, {zero, one});
    for (const auto& h : mixed)
        EXPECT_NEAR(h(0, 0).real(), 1.0, 1e-14);
}

TEST(KDiis, StepDropsOldestHistoryAndKeepsLatestHamiltonianOnSingularity) {
    const CplxMatrix one = xt::ones<Cplx>({1, 1});
    const CplxMatrix two = 2.0 * one;
    const CplxMatrix four = 4.0 * one;
    const CplxMatrix zero = xt::zeros<Cplx>({2, 2});
    KDiis diis(2, {1.0, 0.0});
    diis.step({one, zero}, {one, zero});
    const auto singular = diis.step({two, zero}, {one, zero});
    EXPECT_EQ(singular[0](0, 0), Cplx(2));

    // The active residuals are 1 and 2, giving coefficients (2, -1).
    // The zero-weight point has a different retained rank and must not
    // enter the metric, but its Hamiltonian uses the same coefficients.
    const CplxMatrix identity = xt::eye<Cplx>(2);
    const auto mixed = diis.step({four, identity}, {two, identity});
    EXPECT_NEAR(std::abs(mixed[0](0, 0)), 0, 1e-14);
    EXPECT_NEAR(std::abs(mixed[1](1, 1) + Cplx(1)), 0, 1e-14);
}

TEST(Kpoints, OccupiedDensityKRetainsConjugatePhaseAcrossEmptyBands) {
    CplxMatrix c = {{1., 5., 2.}, {0., 9., 1.}};
    c(1, 0) = Cplx(0, 1);
    const std::array occ{2., 1e-14, .5};
    const auto p = ATV::cpu::gpw::internal::occupied_density_k(c, occ);
    EXPECT_EQ(p(0, 0), Cplx(4, 0));
    EXPECT_EQ(p(1, 1), Cplx(2.5, 0));
    EXPECT_EQ(p(0, 1), Cplx(1, -2));
    EXPECT_EQ(p(1, 0), Cplx(1, 2));
}

TEST(Kpoints, ForEachKPropagatesFirstLocalFailureInMeshOrder) {
    std::array<int, 5> visited{};
    EXPECT_THROW(ATV::cpu::gpw::internal::for_each_k(
                     1, 5, 2,
                     [&](int ik) {
                         visited[ik] = 1;
                         if (ik == 1)
                             throw std::invalid_argument("first");
                         throw std::runtime_error("later");
                     }),
                 std::invalid_argument);
    EXPECT_EQ(visited, (std::array{0, 1, 0, 1, 0}));
}

TEST(KDiis, StepEvictsOldestResidualBeforeReusingLocalProducts) {
    KDiis diis(2, {1.});
    const CplxMatrix a = {{2., 0.}, {0., 0.}};
    const CplxMatrix b = {{0., 0.}, {0., 1.}};
    const CplxMatrix c = {{3., 0.}, {0., 0.}};
    diis.step({a}, {a});
    diis.step({b}, {b});
    const auto out = diis.step({c}, {c});
    EXPECT_NEAR(out[0](0, 0).real(), .3, 1e-14);
    EXPECT_NEAR(out[0](1, 1).real(), .9, 1e-14);
}
