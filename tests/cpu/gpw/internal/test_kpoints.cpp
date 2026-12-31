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
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/gpw/internal/gpw_forces.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"

#include "cpu/gpw/internal/thread_width_helpers.h"

using ATV::cpu::electronic::KPoint;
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
using ATV::cpu::gpw::internal::SpinMatrices;

namespace thr = atv_test::gpw;

namespace
{
using Cplx = std::complex<double>;
constexpr double two_pi = 6.283185307179586476925286766559;

// Closed s/s Gaussian characteristic function for a ket shifted by T.
Cplx ss_image(const GridPrimitive& a, const GridPrimitive& b, const double T[3], const std::array<double, 3>& q)
{
    const double p = a.alpha + b.alpha;
    const double mu = a.alpha * b.alpha / p;
    double distance2 = 0.0;
    double q2 = 0.0;
    double phase = 0.0;
    for (int d = 0; d < 3; ++d)
    {
        const double ket = b.center[d] + T[d];
        const double displacement = a.center[d] - ket;
        distance2 += displacement * displacement;
        q2 += q[d] * q[d];
        phase += q[d] * (a.alpha * a.center[d] + b.alpha * ket) / p;
    }
    return a.coeff * b.coeff * std::pow(M_PI / p, 1.5) * std::exp(-mu * distance2 - q2 / (4.0 * p)) *
           Cplx{std::cos(phase), -std::sin(phase)};
}

/// @brief A sparse complex Bloch grid (most rows exactly zero), a Hermitian
///        density, a potential, and the independent dense results
///        rho = wk χ^T P conj(χ) and V_uv = Σ_g weight V(g) conj(χ_u(g)) χ_v(g).
///
/// Values are binary fractions so this small algebra also admits exact
/// equality across alternative chunk groupings.
struct SparseBlochGridCase
{
    KpointBasisGrid grid;
    CplxMatrix P;
    std::vector<double> potential;
    std::vector<double> initial;
    double wk = 0.25;
    std::vector<double> expected_rho;
    CplxMatrix expected_V;

    SparseBlochGridCase()
    {
        grid.nb = 4;
        grid.npts = 257; // most grid rows are exactly zero
        grid.weight = 0.125;
        grid.chi.assign(1, std::vector<Cplx>(grid.npts * grid.nb));
        for (long g = 0; g < grid.npts; ++g)
        {
            Cplx* v = grid.chi[0].data() + g * grid.nb;
            if (g % 17 == 0)
            {
                v[0] = {0.5, 0.25};
                v[2] = {-0.25, 0.75};
            }
            if (g % 31 == 0)
            {
                v[1] = {0.25, -0.5};
                v[3] = {0.125, 0.375};
            }
        }
        P = CplxMatrix{{Cplx(1.5), Cplx(.125, .25), Cplx(-.0625, .125), Cplx(.125, -.0625)},
                       {Cplx(.125, -.25), Cplx(.75), Cplx(.125, -.125), Cplx(-.0625, .125)},
                       {Cplx(-.0625, -.125), Cplx(.125, .125), Cplx(1.25), Cplx(.0625, .125)},
                       {Cplx(.125, .0625), Cplx(-.0625, -.125), Cplx(.0625, -.125), Cplx(.5)}};
        potential.resize(grid.npts);
        initial.resize(grid.npts);
        for (long g = 0; g < grid.npts; ++g)
        {
            potential[g] = g % 11 == 0 ? 0.0 : (static_cast<int>(g % 9) - 4) / 16.0;
            initial[g] = (g % 7) / 8.0;
        }
        expected_rho = initial;
        expected_V = xt::zeros<Cplx>({4, 4});
        for (long g = 0; g < grid.npts; ++g)
        {
            const Cplx* v = grid.chi[0].data() + g * grid.nb;
            Cplx density{0, 0};
            for (int u = 0; u < grid.nb; ++u)
            {
                for (int t = 0; t < grid.nb; ++t)
                    density += v[u] * P(u, t) * std::conj(v[t]);
            }
            expected_rho[g] += wk * density.real();
            for (int u = 0; u < grid.nb; ++u)
            {
                for (int t = 0; t < grid.nb; ++t)
                    expected_V(u, t) += grid.weight * potential[g] * std::conj(v[u]) * v[t];
            }
        }
    }
};

/// @brief A 2-function, 7-point Bloch grid whose only support is one tiny
///        (1e-12) value; it must not become an epsilon screen.
KpointBasisGrid tiny_support_grid()
{
    KpointBasisGrid grid;
    grid.nb = 2;
    grid.npts = 7;
    grid.weight = 0.5;
    grid.chi.assign(1, std::vector<Cplx>(14));
    grid.chi[0][3 * 2 + 1] = {1e-12, 0.0};
    return grid;
}

} // namespace

TEST(Kpoints, AddLocalKFoldsBothGaussianImagesWithConjugatePhases)
{
    using namespace ATV::cpu::gpw::internal;
    const double L[3] = {20, 20, 20};
    GridPrimitive a{1.0};
    GridPrimitive b{1.0, {20, 0, 0}};
    GpwAtom atom;
    atom.rloc = 0.5;
    atom.cloc = {-2, 1};
    const std::vector<KPoint> kpts = {{{0.25, 0, 0}, 0.5}, {{-0.25, 0, 0}, 0.5}};
    std::vector<CplxMatrix> v(2, CplxMatrix(xt::zeros<Cplx>({2, 2})));
    add_local_k(v, {{a}, {b}}, {atom}, L, kpts, 1e-7);
    // V = (-2 + 4 r²) exp(-2 r²), both AOs reduce to exp(-r²).
    const double exact = (-2 + 4 * 3. / 8) * std::pow(M_PI / 4, 1.5);
    EXPECT_NEAR(v[0](0, 0).real(), exact, 1e-14);
    EXPECT_NEAR(std::abs(v[0](0, 1) - Cplx(0, -exact)), 0, 1e-14);
    EXPECT_EQ(v[0](1, 0), std::conj(v[0](0, 1)));
    EXPECT_EQ(v[1](0, 1), std::conj(v[0](0, 1)));
}

TEST(Kpoints, AddLocalKContractsAngularTermsSharingAnImage)
{
    using namespace ATV::cpu::gpw::internal;
    const double L[3] = {20, 20, 20};
    GpwAtom atom;
    atom.rloc = 0.5;
    atom.cloc = {1};
    const GridPrimitive px{1, {}, {1, 0, 0}};
    const GridPrimitive py{1, {}, {0, 1, 0}, 2};
    std::vector<CplxMatrix> v(1, CplxMatrix(xt::zeros<Cplx>({2, 2})));
    add_local_k(v, {{px, py}, {px}}, {atom}, L, {{{0, 0, 0}, 1}}, 1e-12);
    // Under exp(-4 r²), <xy> vanishes and <x²> = <y²> = 1/8.
    const double moment = std::pow(M_PI / 4, 1.5) / 8;
    EXPECT_NEAR(v[0](0, 0).real(), 5 * moment, 1e-14);
    EXPECT_NEAR(v[0](0, 1).real(), moment, 1e-14);
    EXPECT_NEAR(v[0](1, 1).real(), moment, 1e-14);
}

TEST(Kpoints, AddLocalKForcesContractsImagePhasesAndRadialPowers)
{
    namespace gpw = ATV::cpu::gpw::internal;
    gpw::GpwAtom a;
    gpw::GpwAtom b;
    a.rloc = 0.5;
    a.cloc = {1, 1, 1};
    a.basis = {{GridPrimitive{1}}};
    b.pos[0] = 21;
    b.basis = {{GridPrimitive{1, {21, 0, 0}}}};
    gpw::GpwGeometry geometry({a, b}, {20, 20, 20}, 5, 1e-10, true, gpw::GpwGridTables::none);
    geometry.kpoints = {{{0.25, 0, 0}, 0.5}, {{-0.25, 0, 0}, 0.5}};
    std::vector<CplxMatrix> density(2, CplxMatrix(xt::zeros<Cplx>({2, 2})));
    density[0](1, 0) = density[1](0, 1) = Cplx(0, 1);
    density[0](0, 1) = density[1](1, 0) = Cplx(0, -1);
    std::vector<std::array<double, 3>> force(2);
    gpw::add_local_k_forces(geometry, std::array{0, 1}, density, 1e-12, force);

    // The -1 image puts the second Gaussian at x=1. Its bra phase ±i
    // cancels the conjugate density. For Q=x/4 and variance 1/8 the
    // expectation of 1+4r²+16r⁴ is 25/4 + 3x²/2 + x⁴/16.
    // Differentiate twice the cross integral (pi/4)^1.5 exp(-3x²/4) E[V].
    const double expected = 2 * std::pow(M_PI / 4, 1.5) * std::exp(-0.75) * (1.5 * (6.25 + 1.5 + 0.0625) - 3.25);
    EXPECT_NEAR(force[1][0], expected, 1e-13);
    EXPECT_DOUBLE_EQ(force[1][1], 0);
    EXPECT_DOUBLE_EQ(force[1][2], 0);
    EXPECT_DOUBLE_EQ(force[0][0], -force[1][0]);
}

TEST(Kpoints, AddLocalKForcesDifferentiatesAngularAndGaussianFactors)
{
    namespace gpw = ATV::cpu::gpw::internal;
    gpw::GpwAtom a;
    gpw::GpwAtom b;
    a.rloc = 0.5;
    a.cloc = {1};
    a.basis = {{GridPrimitive{1}}};
    b.pos[0] = 1;
    b.pos[1] = 2;
    b.basis = {{GridPrimitive{1, {1, 2, 0}, {1, 0, 0}}}};
    gpw::GpwGeometry geometry({a, b}, {20, 20, 20}, 5, 1e-10, true, gpw::GpwGridTables::none);
    geometry.kpoints = {{{0, 0, 0}, 1}};
    std::vector<CplxMatrix> density(1, CplxMatrix(xt::zeros<Cplx>({2, 2})));
    density[0](1, 0) = density[0](0, 1) = 1;
    std::vector<std::array<double, 3>> force(2);
    gpw::add_local_k_forces(geometry, std::array{0, 1}, density, 1e-12, force);

    // The s-px integral at R is -3 Rx/4 (pi/4)^1.5 exp(-3 |R|^2/4).
    // Both off-diagonal entries contribute to the negative derivative.
    const double norm = std::pow(M_PI / 4, 1.5) * std::exp(-3.75);
    EXPECT_NEAR(force[1][0], -0.75 * norm, 1e-14);
    EXPECT_NEAR(force[1][1], -4.5 * norm, 1e-14);
    EXPECT_DOUBLE_EQ(force[1][2], 0);
}

TEST(OrbitalSupport, ConstructorPreservesShellRadiiInDerivativeOrder)
{
    using namespace ATV::cpu::gpw::internal;
    // At threshold exp(-4), exp(-alpha*r^2) reaches it at 2/sqrt(alpha).
    // A weaker s term at the same center still uses the larger shell radius.
    const GridPrimitive weak{1, {}, {}, 0.5};
    const GridPrimitive tight{4};
    const GridPrimitive diffuse{1};
    const std::vector<GridBasisFunction> basis{{tight, weak}, {diffuse}};
    std::vector<std::array<GridBasisFunction, 3>> derivatives(basis.size());
    auto raised = weak;
    raised.l[0] = 1;
    derivatives[0][0] = {raised, tight, weak};
    const OrbitalSupport support(basis, std::exp(-8.), derivatives);
    const auto row = support.basis(0);
    ASSERT_EQ(row.size(), 2u);
    EXPECT_NEAR(row[0], 1., 1e-14);
    EXPECT_NEAR(row[1], 2., 1e-14);
    const auto dx = support.derivative(0, 0);
    ASSERT_EQ(dx.size(), 3u);
    EXPECT_NEAR(dx[0], 2., 1e-14);
    EXPECT_NEAR(dx[1], 1., 1e-14);
    EXPECT_NEAR(dx[2], 2., 1e-14);
}

TEST(Kpoints, AddLocalKContractsAngularShellsAndPhasesAtEveryWidth)
{
    using namespace ATV::cpu::gpw::internal;
    const double L[3] = {20, 20, 20};
    const GridPrimitive s{1};
    const GridPrimitive xx{1, {}, {2, 0, 0}};
    const GridPrimitive yy{1, {}, {0, 2, 0}, -2};
    const GridPrimitive shifted{1, {20, 0, 0}, {0, 2, 0}};
    GpwAtom atom;
    atom.rloc = 0.5;
    atom.cloc = {1, -2, 3, -1};
    const std::vector<KPoint> kpts = {{{0.25, 0, 0}, 0.5}, {{-0.25, 0, 0}, 0.5}};
    // Against exp(-4r²), <x²y²>=1/64 and <y⁴>=3/64. Each radial
    // factor 4r² raises the degree-four moment by (7/2 + k).
    const double xy = std::pow(M_PI / 4, 1.5) / 64 * (1 + 3.5 * (-2 + 4.5 * (3 - 5.5)));
    const thr::WidthRestorer restore;
    for (int width : thr::kWidths)
    {
        thr::set_width(width);
        std::vector<CplxMatrix> v(2, CplxMatrix(xt::zeros<Cplx>({3, 3})));
        add_local_k(v, {{s}, {xx, yy}, {shifted}}, {atom}, L, kpts, 1e-7);
        EXPECT_NEAR(v[0](1, 1).real(), 11 * xy, 1e-12);
        EXPECT_NEAR(std::abs(v[0](1, 2) - Cplx(0, 5 * xy)), 0, 1e-12);
        EXPECT_EQ(v[0](2, 1), std::conj(v[0](1, 2)));
        EXPECT_EQ(v[1](1, 2), std::conj(v[0](1, 2)));
    }
}

TEST(Kpoints, BuildOverlapKineticKScreensPrimitivePairsBeforeContraction)
{
    using namespace ATV::cpu::gpw::internal;
    const double L[3] = {20, 20, 20};
    const int m[3] = {0, 0, 0};
    const std::vector<KPoint> kpts = {{{0, 0, 0}, 1}};
    const GridPrimitive a{1};
    const GridPrimitive b{1, {4, 0, 0}};
    const GridPrimitive tight{4, {4, 0, 0}};
    std::vector<CplxMatrix> s;
    std::vector<CplxMatrix> t;
    // At EPS_PGF_ORB=exp(-5), radii sqrt(5) and sqrt(5)/2
    // admit a-b and exclude a-tight at distance 4.
    build_overlap_kinetic_k({{a}, {b, tight}}, {4, 4}, L, m, 1e-12, kpts, s, t, std::exp(-10.));
    const double exact = std::pow(M_PI / 2, 1.5) * std::exp(-8.);
    EXPECT_NEAR(s[0](0, 1).real(), exact, 1e-15);
    EXPECT_NEAR(t[0](0, 1).real(), (1.5 - 8) * exact, 1e-15);
}

TEST(Kpoints, AddNonlocalKbKForcesMatchesNormalizedGaussianGradientAtGamma)
{
    namespace gpw = ATV::cpu::gpw::internal;
    // Unit coupling between normalized s Gaussians of exponent 1 gives
    // E = |<s_A|s_B>|² = exp(-R²), hence F_B = 2R exp(-R²).
    gpw::GpwAtom a;
    gpw::GpwAtom b;
    a.nonlocal.push_back({0, 1 / std::numbers::sqrt2, 1, {1.0}});
    b.pos[0] = 1;
    GridPrimitive s{1, {1, 0, 0}, {0, 0, 0}, std::pow(2 / M_PI, 0.75)};
    b.basis = {{s}};
    const gpw::GpwGeometry geometry({a, b}, {20, 20, 20}, 5, 1e-10, true, gpw::GpwGridTables::none);
    std::vector<std::array<GridBasisFunction, 3>> derivatives(1);
    for (int axis = 0; axis < 3; ++axis)
    {
        auto d = s;
        d.l[axis] = 1;
        d.coeff *= 2;
        derivatives[0][axis].push_back(d);
    }
    const ATV::cpu::linalg::RealMatrix density = xt::ones<double>({1, 1});
    std::vector<std::array<double, 3>> force(2);
    gpw::add_nonlocal_kb_k_forces(geometry, derivatives, std::array{1}, std::span(&density, 1), 1e-12, force);
    EXPECT_NEAR(force[1][0], 2 * std::exp(-1.0), 1e-13);
    EXPECT_DOUBLE_EQ(force[1][1], 0);
    EXPECT_DOUBLE_EQ(force[1][2], 0);
    EXPECT_DOUBLE_EQ(force[0][0], -force[1][0]);
}

TEST(Kpoints, GammaProjectorForceTermsDifferentiateBothPeriodicImageSums)
{
    namespace gpw = ATV::cpu::gpw::internal;
    gpw::GpwAtom a;
    gpw::GpwAtom b;
    a.nonlocal.push_back({0, 1 / std::numbers::sqrt2, 1, {1.0}});
    b.pos[0] = 1;
    GridPrimitive s{1, {1, 0, 0}, {0, 0, 0}, std::pow(2 / M_PI, 0.75)};
    b.basis = {{s}};
    const gpw::GpwGeometry geometry({a, b}, {4, 20, 20}, 5, 1e-10, true, gpw::GpwGridTables::none);
    std::vector<std::array<GridBasisFunction, 3>> derivatives(1);
    for (int axis = 0; axis < 3; ++axis)
        derivatives[0][axis] = gpw::deriv_bf(b.basis[0], axis);
    std::array<std::array<double, 3>, 2> force{};
    gpw::gamma_projector_force_terms(geometry, derivatives, std::array{1}, 1e-12,
                                     [&](int atom, int axis, int mu, int nu, double value) {
                                         EXPECT_EQ(mu, 0);
                                         EXPECT_EQ(nu, 0);
                                         force.at(atom).at(axis) += value;
                                     });
    // E = (Σ_T exp(−(1+T)²/2))². Transverse images are below 1e−80.
    double overlap = 0;
    double moment = 0;
    for (int i = -3; i <= 3; ++i)
    {
        const double x = 1 + 4 * i;
        overlap += std::exp(-x * x / 2);
        moment += x * std::exp(-x * x / 2);
    }
    EXPECT_NEAR(force[1][0], 2 * overlap * moment, 1e-13);
    EXPECT_DOUBLE_EQ(force[0][0], -force[1][0]);
    EXPECT_DOUBLE_EQ(force[1][1], 0);
    EXPECT_DOUBLE_EQ(force[1][2], 0);
}

// ── accumulate_bloch_density_stack ────────────────────────────────────────

TEST(Kpoints, AccumulateBlochDensityStackAppliesComplexPhaseAndTimeReversalWeights)
{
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
    const std::vector<std::vector<double>> expected{{2, 0, 0, 4}, {0, 1, -1, 0}};
    EXPECT_EQ(D, expected);
}

TEST(Kpoints, AccumulateBlochDensityStackRejectsBadShapesBeforeMutation)
{
    const CplxMatrix P = {{Cplx(2), Cplx(0)}, {Cplx(0), Cplx(4)}};
    const std::vector<Cplx> phases{{1, 0}, {0, -1}};
    std::vector<std::vector<double>> D{{7, 8, 9, 10}, {1, 2, 3}};
    const auto before = D;
    EXPECT_THROW(accumulate_bloch_density_stack(P, 1, phases, D), std::invalid_argument);
    EXPECT_EQ(D, before);
}

// ── build_fourier_overlap_links ───────────────────────────────────────────

TEST(Kpoints, BuildFourierOverlapLinksMatchesAnalyticImageSums)
{
    const std::vector<GridBasisFunction> basis{
        {{0.7, {0.2, -0.1, 0.3}, {0, 0, 0}, 0.8}, {1.4, {0.2, -0.1, 0.3}, {0, 0, 0}, -0.2}},
        {{0.9, {-0.4, 0.3, 0.1}, {0, 0, 0}, 0.6}, {1.8, {-0.4, 0.3, 0.1}, {0, 0, 0}, 0.3}}};
    const double L[3] = {2.8, 3.4, 4.1};
    const int m[3] = {1, 1, 1};
    const std::vector<double> radii{20.0, 20.0};
    const std::array<double, 3> q{0.37, -0.24, 0.19};
    const std::array<double, 3> near_q{0.370000001, -0.24, 0.19};
    const std::array<double, 3> opposite{-q[0], -q[1], -q[2]};
    // Nonadjacent equal q groups, distinct ket phases, a nearby q that must
    // never be merged by a tolerance, opposite q, and the ordinary q=0 limit.
    const std::vector<FourierOverlapLink> links{
        {{0.0, 0.0, 0.0}, q},           {{0.25, -0.3, 0.1}, opposite},   {{-0.25, 0.2, -0.4}, q},
        {{0.1, 0.2, 0.3}, near_q},      {{-0.15, 0.3, -0.25}, opposite}, {{0.125, -0.2, 0.4}, q},
        {{0.125, -0.2, 0.4}, {0, 0, 0}}};
    const auto batch = build_fourier_overlap_links(basis, radii, L, m, 0.0, links);
    ASSERT_EQ(batch.size(), links.size());
    for (std::size_t link = 0; link < links.size(); ++link)
    {
        ASSERT_EQ(batch[link].size(), 4u);
        const auto single =
            build_fourier_overlap_links(basis, radii, L, m, 0.0, std::span<const FourierOverlapLink>(&links[link], 1));
        for (int i = 0; i < 2; ++i)
        {
            for (int j = 0; j < 2; ++j)
            {
                Cplx want{0, 0};
                for (int tx = -1; tx <= 1; ++tx)
                {
                    for (int ty = -1; ty <= 1; ++ty)
                    {
                        for (int tz = -1; tz <= 1; ++tz)
                        {
                            const double T[3] = {tx * L[0], ty * L[1], tz * L[2]};
                            const auto& k = links[link].ket_frac;
                            const double angle = two_pi * (k[0] * tx + k[1] * ty + k[2] * tz);
                            const Cplx bloch{std::cos(angle), std::sin(angle)};
                            for (const auto& a : basis[i])
                            {
                                for (const auto& b : basis[j])
                                    want += bloch * ss_image(a, b, T, links[link].q_bohr);
                            }
                        }
                    }
                }
                const std::size_t index = 2 * i + j;
                EXPECT_NEAR(std::abs(batch[link][index] - want), 0.0, 2e-13) << "link " << link << " element " << index;
                // Supplementary split-vs-batch identity; the absolute oracle
                // remains the closed characteristic-function image sum above.
                EXPECT_EQ(batch[link][index], single[0][index]);
            }
        }
    }
}

TEST(Kpoints, BuildFourierOverlapLinksIsCovariantUnderTranslationAndConjugation)
{
    std::vector<GridBasisFunction> basis{
        {{0.7, {0.2, -0.1, 0.3}, {1, 0, 0}, 0.8}},
        {{0.9, {-0.4, 0.3, 0.1}, {2, 0, 0}, 0.6}, {0.9, {-0.4, 0.3, 0.1}, {0, 2, 0}, -0.6}}};
    const double L[3] = {2.8, 3.4, 4.1};
    const int m[3] = {1, 1, 0};
    const std::vector<double> radii{20.0, 20.0};
    const std::array<double, 3> q{0.37, -0.24, 0.19};
    const std::vector<FourierOverlapLink> links{
        {{0.25, -0.3, 0.1}, q}, {{-0.15, 0.2, -0.4}, q}, {{-0.25, 0.3, -0.1}, {-q[0], -q[1], -q[2]}}};
    const auto original = build_fourier_overlap_links(basis, radii, L, m, 0.0, links);
    const double shift[3] = {0.13, -0.27, 0.19};
    for (auto& function : basis)
    {
        for (auto& primitive : function)
        {
            for (int d = 0; d < 3; ++d)
                primitive.center[d] += shift[d];
        }
    }
    const auto translated = build_fourier_overlap_links(basis, radii, L, m, 0.0, links);
    for (std::size_t link = 0; link < links.size(); ++link)
    {
        double angle = 0;
        for (int d = 0; d < 3; ++d)
            angle += links[link].q_bohr[d] * shift[d];
        const Cplx factor{std::cos(angle), -std::sin(angle)};
        for (std::size_t entry = 0; entry < 4; ++entry)
            EXPECT_NEAR(std::abs(translated[link][entry] - factor * original[link][entry]), 0.0, 2e-13);
    }
    for (std::size_t entry = 0; entry < 4; ++entry)
        EXPECT_NEAR(std::abs(original[2][entry] - std::conj(original[0][entry])), 0.0, 2e-13);
}

TEST(Kpoints, BuildFourierOverlapLinksPropagatesInvalidDomainAndWorkerExceptions)
{
    std::vector<GridBasisFunction> basis{{{0.7, {0, 0, 0}, {0, 0, 0}, 1.0}}};
    const double L[3] = {2.8, 3.4, 4.1};
    const int m[3] = {0, 0, 0};
    const std::vector<FourierOverlapLink> links{{{0.25, 0, 0}, {0.2, 0.1, -0.3}}};
    EXPECT_THROW(build_fourier_overlap_links(basis, {}, L, m, 0.0, links), std::invalid_argument);
    auto invalid = links;
    invalid[0].q_bohr[1] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(build_fourier_overlap_links(basis, {20.0}, L, m, 0.0, invalid), std::invalid_argument);
    // A primitive-domain error originates on an AO-row worker, and must be
    // rethrown on the caller thread rather than terminating an OpenMP region.
    basis[0][0].alpha = -0.7;
    EXPECT_THROW(build_fourier_overlap_links(basis, {20.0}, L, m, 0.0, links), std::invalid_argument);
}

// ── collocate_density_k / integrate_potential_k ───────────────────────────

TEST(Kpoints, CollocateDensityKMatchesDenseAlgebraAtOneAndEightThreads)
{
    const thr::WidthRestorer restorer;
    const SparseBlochGridCase c;
    thr::set_width(1);
    auto rho_one = c.initial;
    collocate_density_k(c.grid, 0, c.P, c.wk, rho_one);
    thr::set_width(8);
    auto rho_eight = c.initial;
    collocate_density_k(c.grid, 0, c.P, c.wk, rho_eight);
    for (long g = 0; g < c.grid.npts; ++g)
    {
        EXPECT_NEAR(rho_one[g], c.expected_rho[g], 2e-14) << "grid point " << g;
        EXPECT_DOUBLE_EQ(rho_one[g], rho_eight[g]) << "grid point " << g;
    }
}

TEST(Kpoints, CollocateDensityKCountsCrossTermsAcrossRealAndImaginaryBlocks)
{
    // P = c c^H with c = (1, ..., 1, i). The last basis value is 1+2i,
    // so chi^T c = 66(1+i) + i(1+2i) = 64+67i.
    constexpr int nb = 67;
    KpointBasisGrid grid;
    grid.nb = nb;
    grid.npts = 1;
    grid.chi = {std::vector<Cplx>(nb, Cplx(1, 1))};
    grid.chi[0].back() = Cplx(1, 2);
    CplxMatrix P = xt::ones<Cplx>({nb, nb});
    for (int u = 0; u < nb - 1; ++u)
    {
        P(u, nb - 1) = Cplx(0, -1);
        P(nb - 1, u) = Cplx(0, 1);
    }
    std::vector<double> rho(1);
    collocate_density_k(grid, 0, P, 1.0, rho);
    EXPECT_DOUBLE_EQ(rho[0], 64 * 64 + 67 * 67);
}

TEST(Kpoints, IntegratePotentialKMatchesDenseAlgebraAtOneAndEightThreads)
{
    const thr::WidthRestorer restorer;
    const SparseBlochGridCase c;
    thr::set_width(1);
    const auto V_one = integrate_potential_k(c.grid, 0, c.potential);
    thr::set_width(8);
    const auto V_eight = integrate_potential_k(c.grid, 0, c.potential);
    for (int u = 0; u < c.grid.nb; ++u)
    {
        for (int t = 0; t < c.grid.nb; ++t)
        {
            EXPECT_NEAR(std::abs(V_one(u, t) - c.expected_V(u, t)), 0.0, 2e-14);
            EXPECT_EQ(V_one(u, t), V_eight(u, t));
        }
    }
}

TEST(Kpoints, CollocateDensityKCouplesDisjointRealAndImaginarySupport)
{
    KpointBasisGrid grid;
    grid.nb = 2;
    grid.npts = 1;
    grid.chi = {{Cplx(1), Cplx(0, 2)}};
    const CplxMatrix P = {{Cplx(3), Cplx(0, 1)}, {Cplx(0, -1), Cplx(2)}};
    std::vector<double> rho(1);
    collocate_density_k(grid, 0, P, 1.0, rho);
    // (1, 2i) P (1, -2i)^T = 3 + 8 + 2 + 2.
    EXPECT_DOUBLE_EQ(rho[0], 15.0);
}

TEST(Kpoints, IntegratePotentialKCouplesDisjointRealAndImaginarySupport)
{
    KpointBasisGrid grid;
    grid.nb = 2;
    grid.npts = 1;
    grid.weight = 0.5;
    grid.chi = {{Cplx(1), Cplx(0, 2)}};
    const auto V = integrate_potential_k(grid, 0, {-2.0});
    // Minus the outer product (1, -2i)^T (1, 2i).
    EXPECT_EQ(V(0, 0), Cplx(-1));
    EXPECT_EQ(V(0, 1), Cplx(0, -2));
    EXPECT_EQ(V(1, 0), Cplx(0, 2));
    EXPECT_EQ(V(1, 1), Cplx(-4));
}

TEST(Kpoints, IntegratePotentialKCombinesOverlappingSupportsAcrossBlocks)
{
    KpointBasisGrid grid;
    grid.nb = 71;
    grid.npts = 2;
    grid.weight = 0.5;
    grid.chi.resize(1);
    for (int u = 0; u < grid.nb; ++u)
        grid.chi[0].emplace_back(u % 3, u % 5);
    for (int u = 0; u < grid.nb; ++u)
        grid.chi[0].emplace_back(u % 3, -(u % 5));

    // The two rows are conjugates. Weights 2 and -1 give Re(a* b) + 3i Im(a* b).
    const auto V = integrate_potential_k(grid, 0, {4.0, -2.0});
    for (int u = 0; u < grid.nb; ++u)
    {
        for (int v = 0; v < grid.nb; ++v)
        {
            const auto product = std::conj(grid.chi[0][u]) * grid.chi[0][v];
            EXPECT_EQ(V(u, v), Cplx(product.real(), 3 * product.imag()));
        }
    }
}

TEST(Kpoints, CollocateDensityKKeepsTinySupportAndSkipsZeroWeight)
{
    const KpointBasisGrid grid = tiny_support_grid();
    const CplxMatrix P = {{Cplx(1), Cplx(0)}, {Cplx(0), Cplx(1)}};
    std::vector<double> rho(7, 0.0);
    collocate_density_k(grid, 0, P, 1.0, rho);
    EXPECT_GT(rho[3], 0.0);
    EXPECT_NEAR(rho[3], 1e-24, 2e-39);
    for (int g = 0; g < 7; ++g)
    {
        if (g != 3)
        {
            EXPECT_DOUBLE_EQ(rho[g], 0.0);
        }
    }
    const auto before = rho;
    collocate_density_k(grid, 0, P, 0.0, rho);
    EXPECT_EQ(rho, before);
}

TEST(Kpoints, IntegratePotentialKKeepsTinySupportAndExactZeros)
{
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

namespace
{
// Unit spacing and exp(-40) < 1e-12 leave just two points on the partial tile.
// The image at z = -1 contributes at z = 6. The factor exp(10) cancels
// exp(-40 * 0.5^2) at y = 4 and 5. At k_z = 1/4 the rows are (i,2) and (i,0).
constexpr long edge = (4 * 6 + 4) * 7 + 6;
constexpr long corner = (4 * 6 + 5) * 7 + 6;

KpointBasisGrid partial_tile_grid()
{
    using namespace ATV::cpu::gpw::internal;
    const ATV::cpu::gpw::UniformGrid grid{{5, 6, 7}, {5, 6, 7}};
    const GridPrimitive image{40, {4, 4.5, -1}, {}, std::exp(10.0)};
    const GridPrimitive home{40, {4, 4, 6}, {}, 2};
    const std::vector<KPoint> ks = {{{0, 0, 0.25}, 0.5}, {{0, 0, -0.5}, 0.5}};
    return build_kpoint_basis_grid(grid, {{image}, {home}, {}}, ks, 1e-12, BlochLayout::panels);
}
} // namespace

TEST(KpointBasisGrid, UnpackRestoresImagePhaseAtPartialTileCorner)
{
    const auto table = partial_tile_grid();
    ASSERT_TRUE(table.chi.empty());
    for (std::size_t k = 0; k < 2; ++k)
    {
        const auto values = table.unpack(k);
        ASSERT_EQ(values.size(), 630u);
        const Cplx phase = k == 0 ? Cplx(0, 1) : Cplx(-1);
        for (long g = 0; g < table.npts; ++g)
        {
            EXPECT_NEAR(std::abs(values[3 * g] - (g == edge || g == corner ? phase : Cplx{})), 0, 1e-15);
            EXPECT_EQ(values[3 * g + 1], g == edge ? Cplx(2) : Cplx{});
            EXPECT_EQ(values[3 * g + 2], Cplx{});
        }
    }
}

TEST(Kpoints, CollocateDensityKScattersPartialTileToGrid)
{
    const auto table = partial_tile_grid();
    CplxMatrix P = xt::eye<Cplx>(3);
    P(0, 1) = Cplx(0, -0.5);
    P(1, 0) = std::conj(P(0, 1));
    std::vector<double> rho(table.npts, 0.25);
    collocate_density_k(table, 0, P, 0.5, rho);
    // Half the quadratic form is (1 + 4 + 2) / 2 at the edge and 1/2 at the corner.
    for (long g = 0; g < table.npts; ++g)
        EXPECT_NEAR(rho[g], 0.25 + (g == edge ? 3.5 : g == corner ? 0.5 : 0.0), 1e-15) << "grid point " << g;
}

TEST(Kpoints, IntegratePotentialKGathersPartialTileFromGrid)
{
    const auto table = partial_tile_grid();
    std::vector<double> potential(table.npts, 1.0);
    potential[edge] = -2;
    potential[corner] = 3;
    const auto V = integrate_potential_k(table, 0, potential);
    // Unit volume per point gives -2 conj(i,2)^T (i,2) + 3 conj(i,0)^T (i,0).
    CplxMatrix expected = xt::zeros<Cplx>({3, 3});
    expected(0, 0) = 1;
    expected(0, 1) = Cplx(0, 4);
    expected(1, 0) = Cplx(0, -4);
    expected(1, 1) = -8;
    for (int u = 0; u < table.nb; ++u)
    {
        for (int v = 0; v < table.nb; ++v)
            EXPECT_NEAR(std::abs(V(u, v) - expected(u, v)), 0, 1e-15) << u << "," << v;
    }
}

// The multi-k KS block (the GW / k-point path) on a real Bloch basis grid,
// bitwise at every width.
TEST(Kpoints, IntegratePotentialKIsThreadIndependent)
{
    const ATV::cpu::gpw::UniformGrid grid = thr::cube_grid(24);
    const std::vector<GridBasisFunction> basis = thr::lattice_basis();
    std::vector<KPoint> kpts(1);
    kpts[0].frac[0] = 0.25;
    kpts[0].frac[1] = 0.0;
    kpts[0].frac[2] = 0.0;
    kpts[0].weight = 1.0;
    const std::vector<double> V_r = thr::pseudo_field(grid);

    using ATV::cpu::gpw::internal::BlochLayout;
    const thr::WidthRestorer restore;
    for (auto layout : {BlochLayout::dense, BlochLayout::panels})
    {
        thr::set_width(1);
        const KpointBasisGrid kbg = ATV::cpu::gpw::internal::build_kpoint_basis_grid(grid, basis, kpts, 1e-10, layout);
        const CplxMatrix ref = integrate_potential_k(kbg, 0, V_r);

        for (int w : thr::kWidths)
        {
            thr::set_width(w);
            const CplxMatrix got = integrate_potential_k(kbg, 0, V_r);
            ASSERT_EQ(got.shape(0), ref.shape(0)) << "thread count " << w;
            for (std::size_t u = 0; u < ref.shape(0); ++u)
            {
                for (std::size_t t = 0; t < ref.shape(1); ++t)
                    ASSERT_EQ(got(u, t), ref(u, t)) << "thread count " << w << " at (" << u << "," << t << ")";
            }
        }
    }
}

TEST(KOrth, ConstructorRejectsEmptyRetainedSubspace)
{
    const CplxMatrix overlap = xt::zeros<Cplx>({2, 2});
    EXPECT_THROW(KOrth(overlap, 1e-10), std::runtime_error);
}

/// Carbon-like shells s, p, s: 2 electrons fill s, 2 are shared by three p.
TEST(Kpoints, AtomicSharesFillFirstContractionsAndSpreadOverSublevels)
{
    namespace gpw = ATV::cpu::gpw::internal;
    gpw::GpwAtom atom;
    atom.z_val = 4;
    atom.basis_l = {0, 0, 1, 1, 1};
    atom.basis.resize(5);
    ATV::cpu::gpw::internal::CplxMatrix overlap = xt::eye<std::complex<double>>(5);
    const std::vector<KOrth> orth{KOrth(overlap, 1e-10)};
    const auto shares = gpw::atomic_shares({atom}, orth);
    const std::vector<double> expected{0.5, 0, 1. / 6, 1. / 6, 1. / 6};
    ASSERT_EQ(shares.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i)
        EXPECT_NEAR(shares[i], expected[i], 1e-15) << i;

    atom.z_val = 11; // more than the ten electrons of the shells
    EXPECT_TRUE(gpw::atomic_shares({atom}, orth).empty());
    atom.basis_l.clear();
    EXPECT_TRUE(gpw::atomic_shares({atom}, orth).empty());
}

TEST(Kpoints, AtomicDensityKHoldsElectronsInScaledBasis)
{
    ATV::cpu::gpw::internal::CplxMatrix overlap = xt::eye<std::complex<double>>(2);
    overlap(0, 0) = 4;
    overlap(0, 1) = overlap(1, 0) = 0.5;
    const auto density = ATV::cpu::gpw::internal::atomic_density_k({0.25, 0.75}, 8, overlap);
    EXPECT_EQ(density(0, 0), 0.5);
    EXPECT_EQ(density(1, 1), 6.);
    EXPECT_EQ(density(0, 1), 0.);
}

TEST(Kpoints, DiagonalizeKBackTransformsRealSpectrumAfterRankTruncation)
{
    // X = diag(1, 1/2) on the retained space. The reduced matrix
    // [[2, 1], [1, 2]] has normalized symmetric and antisymmetric modes.
    CplxMatrix overlap = xt::zeros<Cplx>({3, 3});
    overlap(0, 0) = 1;
    overlap(1, 1) = 4;
    CplxMatrix h = xt::zeros<Cplx>({3, 3});
    h(0, 0) = 2;
    h(0, 1) = h(1, 0) = 2;
    h(1, 1) = 8;
    h(2, 2) = -10;
    const auto [eps, c] = ATV::cpu::gpw::internal::diagonalize_k(h, KOrth(overlap, 1e-10));
    ASSERT_EQ(eps.size(), 2u);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(eps[i], 1 + 2 * i, 1e-12);
        EXPECT_NEAR(std::norm(c(0, i)), 0.5, 1e-12);
        EXPECT_NEAR(std::abs(2.0 * c(1, i) - (2.0 * i - 1.0) * c(0, i)), 0, 1e-12);
        EXPECT_NEAR(std::abs(c(2, i)), 0, 1e-12);
    }
}

TEST(Kpoints, DiagonalizeKOrdersComplexSpectrumAfterRankTruncation)
{
    CplxMatrix overlap = xt::zeros<Cplx>({3, 3});
    overlap(0, 0) = 1;
    overlap(1, 1) = 4;
    overlap(2, 2) = 1e-12;
    CplxMatrix h = xt::zeros<Cplx>({3, 3});
    h(0, 1) = Cplx(0, 2);
    h(1, 0) = std::conj(h(0, 1));
    h(2, 2) = -10;
    const auto [eps, c] = ATV::cpu::gpw::internal::diagonalize_k(h, KOrth(overlap, 1e-10));
    ASSERT_EQ(eps.size(), 2u);
    EXPECT_NEAR(eps[0], -1, 1e-12);
    EXPECT_NEAR(eps[1], 1, 1e-12);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(std::abs(c(2, i)), 0, 1e-12);
        EXPECT_NEAR(std::abs(h(0, 1) * c(1, i) - eps[i] * c(0, i)), 0, 1e-12);
    }
}

// S = diag(1,4,0) retains two directions. In that basis H is the
// exchange matrix with eigenvalues ±1 and equal orbital weights.
TEST(Kpoints, DiagonalizeKRetainsRealSubspace)
{
    CplxMatrix overlap = xt::zeros<Cplx>({3, 3});
    overlap(0, 0) = 1;
    overlap(1, 1) = 4;
    CplxMatrix h = xt::zeros<Cplx>({3, 3});
    h(0, 1) = h(1, 0) = 2;
    h(2, 2) = -10;
    const auto [eps, c] = ATV::cpu::gpw::internal::diagonalize_k(h, KOrth(overlap, 1e-10));
    ASSERT_EQ(eps.size(), 2u);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(eps[i], 2 * i - 1, 1e-12);
        EXPECT_NEAR(std::norm(c(0, i)), 0.5, 1e-12);
        EXPECT_NEAR(std::abs(2.0 * c(1, i) - eps[i] * c(0, i)), 0, 1e-12);
        EXPECT_NEAR(std::abs(c(2, i)), 0, 1e-12);
    }
}

// With P = |0><0| and X = diag(1,1/2), the upper residual is -H01/2.
TEST(Kpoints, KDiisErrorPreservesSmallImaginaryPart)
{
    CplxMatrix overlap = xt::zeros<Cplx>({2, 2});
    overlap(0, 0) = 1;
    overlap(1, 1) = 4;
    CplxMatrix x = xt::zeros<Cplx>({2, 2});
    x(0, 0) = 1;
    x(1, 1) = 0.5;
    CplxMatrix p = xt::zeros<Cplx>({2, 2});
    p(0, 0) = 1;
    CplxMatrix h = xt::zeros<Cplx>({2, 2});
    for (double phase : {0.0, 1e-15})
    {
        h(0, 1) = Cplx(2, phase);
        h(1, 0) = std::conj(h(0, 1));
        const auto error = ATV::cpu::gpw::internal::k_diis_error(h, p, overlap, x);
        EXPECT_DOUBLE_EQ(error(0, 1).real(), -1);
        EXPECT_DOUBLE_EQ(error(0, 1).imag(), -phase / 2);
        EXPECT_EQ(error(1, 0), -std::conj(error(0, 1)));
    }
}

// ── natural_orbitals_k ────────────────────────────────────────────────────

// [Contract] P = C C† of two S-orthonormal Bloch orbitals in a non-orthogonal
// Hermitian basis has occupations {0, 1, 1}; the two most occupied natural
// orbitals rebuild P.
TEST(Kpoints, NaturalOrbitalsKRecoverDensityInNonOrthogonalBasis)
{
    const CplxMatrix S{{Cplx(1.0, 0.0), Cplx(0.3, 0.2), Cplx(0.1, 0.0)},
                       {Cplx(0.3, -0.2), Cplx(1.0, 0.0), Cplx(0.0, 0.25)},
                       {Cplx(0.1, 0.0), Cplx(0.0, -0.25), Cplx(1.0, 0.0)}};
    const CplxMatrix V{
        {Cplx(1.0, 0.0), Cplx(0.0, 0.0)}, {Cplx(0.5, 0.1), Cplx(1.0, 0.0)}, {Cplx(0.0, 0.0), Cplx(0.3, -0.2)}};
    const CplxMatrix C = ATV::cpu::linalg::lowdin_orthonormalize_k(V, S);
    CplxMatrix P = xt::zeros<Cplx>({static_cast<std::size_t>(3), static_cast<std::size_t>(3)});
    for (std::size_t i = 0; i < 3; ++i)
    {
        for (std::size_t j = 0; j < 3; ++j)
        {
            for (std::size_t o = 0; o < 2; ++o)
                P(i, j) += C(i, o) * std::conj(C(j, o));
        }
    }

    const KOrth orth(S, 1e-10);
    auto [occ, nat] = natural_orbitals_k(P, S, orth);
    ASSERT_EQ(occ.size(), std::size_t(3));
    EXPECT_NEAR(occ[0], 0.0, 1e-12);
    EXPECT_NEAR(occ[1], 1.0, 1e-12);
    EXPECT_NEAR(occ[2], 1.0, 1e-12);

    for (std::size_t i = 0; i < 3; ++i)
    {
        for (std::size_t j = 0; j < 3; ++j)
        {
            Cplx pij(0.0, 0.0);
            for (std::size_t o = 1; o < 3; ++o)
                pij += nat(i, o) * std::conj(nat(j, o));
            EXPECT_NEAR(std::abs(pij - P(i, j)), 0.0, 1e-12) << "P mismatch at (" << i << "," << j << ")";
        }
    }
}

// ── KDiis ─────────────────────────────────────────────────────────────────

TEST(KDiis, ConstructorRejectsNonPositiveHistoryDepth)
{
    EXPECT_THROW((KDiis(0, {1.0}, {}, {})), std::invalid_argument);
    EXPECT_THROW((KDiis(-1, {1.0}, {}, {})), std::invalid_argument);
}

// The cross-owner residual reduction runs only through the explicit reducer,
// and it changes the extrapolation coefficients.
TEST(KDiis, StepReducesResidualBlockThroughExplicitReducer)
{
    int reductions = 0;
    const CplxMatrix h1 = {{1.0, 0.0}, {0.0, 2.0}};
    const CplxMatrix h2 = {{3.0, 0.0}, {0.0, 4.0}};
    const CplxMatrix e1 = {{2.0, 0.0}, {0.0, 0.0}};
    const CplxMatrix e2 = {{0.0, 0.0}, {0.0, 1.0}};
    SpinMatrices a{{h1}};
    SpinMatrices b = a;
    KDiis local(2, {1.0}, a, {{e1}});
    KDiis distributed(2, {1.0}, b, {{e1}}, [&](double* block, int count) {
        ++reductions;
        ASSERT_EQ(count, 4); // residual block only, no constraint row
        EXPECT_DOUBLE_EQ(block[0], 4.0);
        EXPECT_DOUBLE_EQ(block[3], 1.0);
        block[3] += 3.0; // another owner's independent residual contribution
    });
    local.step(a, {{e1}});
    distributed.step(b, {{e1}});
    EXPECT_EQ(reductions, 0);
    a[0][0] = b[0][0] = h2;
    local.step(a, {{e2}});
    distributed.step(b, {{e2}});
    EXPECT_EQ(reductions, 1);
    EXPECT_NEAR(a[0][0](0, 0).real(), 2.6, 1e-14);
    EXPECT_NEAR(b[0][0](0, 0).real(), 2.0, 1e-14);
}

TEST(KDiis, StepRetainsIndependentSmallResiduals)
{
    // Orthogonal residuals of lengths t and 2t minimize t²(c1² + 4c2²)
    // at c2 = 1/5 under c1 + c2 = 1, regardless of the magnitude of t.
    const CplxMatrix first = {{1., 0.}, {0., 0.}};
    const CplxMatrix second = {{0., 0.}, {0., 1.}};
    for (const double t : {1., 1e-10})
    {
        SpinMatrices mixed{{first}};
        KDiis diis(2, {1.}, mixed, mixed);
        diis.step(mixed, {{t * first}});
        mixed[0][0] = second;
        diis.step(mixed, {{2 * t * second}});
        EXPECT_NEAR(mixed[0][0](0, 0).real(), 0.8, 1e-14);
        EXPECT_NEAR(mixed[0][0](1, 1).real(), 0.2, 1e-14);
    }
}

TEST(KDiis, StepKeepsResidualMetricNonnegativeForSignedWeights)
{
    const CplxMatrix zero = xt::zeros<std::complex<double>>({1, 1});
    const CplxMatrix one = xt::ones<std::complex<double>>({1, 1});
    const CplxMatrix four = 4.0 * one;
    SpinMatrices mixed{{zero, zero}};
    KDiis diis(2, {-0.5, 1.5}, mixed, mixed);

    // Minimize 0.5 c1² + 1.5 c2² with c1+c2=1: c2=1/4.
    diis.step(mixed, {{one, zero}});
    mixed = {{four, four}};
    diis.step(mixed, {{zero, one}});
    for (const auto& h : mixed[0])
        EXPECT_NEAR(h(0, 0).real(), 1.0, 1e-14);
}

TEST(KDiis, StepExtrapolatesSmallIndependentResiduals)
{
    // Orthogonal residuals minimize 1e-20 (4 c1² + c2²) at (1/5, 4/5)
    // subject to c1 + c2 = 1, even below the absolute scale of roundoff.
    const CplxMatrix h1 = xt::eye<Cplx>(2);
    const CplxMatrix h2 = 6.0 * h1;
    const CplxMatrix e1 = {{2e-10, 0.0}, {0.0, 0.0}};
    const CplxMatrix e2 = {{0.0, 0.0}, {0.0, 1e-10}};
    SpinMatrices mixed{{h1}};
    KDiis diis(2, {1.0}, mixed, {{e1}});
    diis.step(mixed, {{e1}});
    mixed[0][0] = h2;
    diis.step(mixed, {{e2}});
    EXPECT_NEAR(mixed[0][0](0, 0).real(), 5.0, 1e-14);
}

TEST(KDiis, StepSharesSmallResidualPivotAndFallbackAcrossSpins)
{
    // In units of 1e-10 the two spin errors are (2,0) and (0,1).
    // Minimize 4 c1² + c2² with c1+c2=1. Separate solves would select
    // different iterations, whereas the joint minimum gives c2=4/5.
    const CplxMatrix zero = xt::zeros<Cplx>({1, 1});
    const CplxMatrix one = xt::ones<Cplx>({1, 1});
    const CplxMatrix small = 1e-10 * one;
    SpinMatrices mixed{{zero}, {one}};
    KDiis diis(2, {1.0}, mixed, mixed);
    const auto* alpha = mixed[0][0].data();
    const auto* beta = mixed[1][0].data();
    diis.step(mixed, {{2.0 * small}, {zero}});
    EXPECT_EQ(mixed[0][0](0, 0), Cplx(0));
    EXPECT_EQ(mixed[1][0](0, 0), Cplx(1));
    mixed[0][0](0, 0) = 1;
    mixed[1][0](0, 0) = 0;
    diis.step(mixed, {{zero}, {small}});
    EXPECT_EQ(alpha, mixed[0][0].data());
    EXPECT_EQ(beta, mixed[1][0].data());
    EXPECT_NEAR(mixed[0][0](0, 0).real(), 0.8, 1e-14);
    EXPECT_NEAR(mixed[1][0](0, 0).real(), 0.2, 1e-14);

    // An identical pair of residuals makes the bordered system singular.
    mixed[0][0](0, 0) = 0;
    mixed[1][0](0, 0) = 1;
    diis.step(mixed, {{zero}, {small}});
    EXPECT_EQ(alpha, mixed[0][0].data());
    EXPECT_EQ(beta, mixed[1][0].data());
    EXPECT_EQ(mixed[0][0](0, 0), Cplx(0));
    EXPECT_EQ(mixed[1][0](0, 0), Cplx(1));
}

TEST(KDiis, StepDropsOldestHistoryAndKeepsLatestHamiltonianOnSingularity)
{
    const CplxMatrix one = xt::ones<Cplx>({1, 1});
    const CplxMatrix two = 2.0 * one;
    const CplxMatrix four = 4.0 * one;
    const CplxMatrix zero = xt::zeros<Cplx>({2, 2});
    SpinMatrices mixed{{one, zero}};
    KDiis diis(2, {1.0, 0.0}, mixed, mixed);
    diis.step(mixed, {{one, zero}});
    mixed[0][0] = two;
    diis.step(mixed, {{one, zero}});
    EXPECT_EQ(mixed[0][0](0, 0), Cplx(2));

    // The active residuals are 1 and 2, giving coefficients (2, -1).
    // The zero-weight point has a different retained rank and must not
    // enter the metric, but its Hamiltonian uses the same coefficients.
    const CplxMatrix identity = xt::eye<Cplx>(2);
    mixed = {{four, identity}};
    diis.step(mixed, {{two, identity}});
    EXPECT_NEAR(std::abs(mixed[0][0](0, 0)), 0, 1e-14);
    EXPECT_NEAR(std::abs(mixed[0][1](1, 1) + Cplx(1)), 0, 1e-14);
}

TEST(Kpoints, OccupiedDensityKRetainsConjugatePhaseAcrossEmptyBands)
{
    CplxMatrix c = {{1., 5., 2.}, {0., 9., 1.}};
    c(1, 0) = Cplx(0, 1);
    const std::array occ{2., 1e-14, .5};
    const auto p = ATV::cpu::gpw::internal::occupied_density_k(c, occ);
    EXPECT_EQ(p(0, 0), Cplx(4, 0));
    EXPECT_EQ(p(1, 1), Cplx(2.5, 0));
    EXPECT_EQ(p(0, 1), Cplx(1, -2));
    EXPECT_EQ(p(1, 0), Cplx(1, 2));
}

/// Methfessel-Paxton occupations below the Fermi level can exceed 2, and the
/// negative ones above it restore the electron count.
TEST(Kpoints, OccupiedDensityKKeepsNegativeOccupations)
{
    const CplxMatrix c = xt::eye<Cplx>(3);
    const std::array occ{2.1, -0.1, 0.0};
    const auto p = ATV::cpu::gpw::internal::occupied_density_k(c, occ);
    EXPECT_EQ(p(0, 0), Cplx(2.1));
    EXPECT_EQ(p(1, 1), Cplx(-0.1));
    EXPECT_EQ(p(2, 2), Cplx(0.0));
}

TEST(Kpoints, ForEachKPropagatesFirstLocalFailureInMeshOrder)
{
    std::array<int, 5> visited{};
    EXPECT_THROW(ATV::cpu::gpw::internal::for_each_k(1, 5, 2,
                                                     [&](int ik) {
                                                         visited[ik] = 1;
                                                         if (ik == 1)
                                                             throw std::invalid_argument("first");
                                                         throw std::runtime_error("later");
                                                     }),
                 std::invalid_argument);
    EXPECT_EQ(visited, (std::array{0, 1, 0, 1, 0}));
}

TEST(KDiis, StepEvictsOldestResidualBeforeReusingLocalProducts)
{
    const CplxMatrix a = {{2., 0.}, {0., 0.}};
    const CplxMatrix b = {{0., 0.}, {0., 1.}};
    const CplxMatrix c = {{3., 0.}, {0., 0.}};
    SpinMatrices out{{a}};
    KDiis diis(2, {1.}, out, out);
    diis.step(out, {{a}});
    out[0][0] = b;
    diis.step(out, {{b}});
    out[0][0] = c;
    diis.step(out, {{c}});
    EXPECT_NEAR(out[0][0](0, 0).real(), .3, 1e-14);
    EXPECT_NEAR(out[0][0](1, 1).real(), .9, 1e-14);
}
