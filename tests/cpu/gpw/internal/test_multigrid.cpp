/// @file tests/cpu/gpw/internal/test_multigrid.cpp
/// @brief Unit tests of cpu/gpw/internal/multigrid.h: CP2K-style multigrid
///        level construction, exponent->level assignment, the adjoint
///        trilinear and spectral prolong/restrict transfers, the product
///        collocation / integration kernels (Γ and Bloch image-cell), and the
///        multi-level MAIN product path.
///
/// The load-bearing property is ADJOINTNESS: restrict must be the exact
/// transpose of prolong w.r.t. the grid integration inner products. That is what
/// keeps the integrated KS matrix the exact gradient of the collocated energy
/// across the level transfer, so a multigrid SCF stays variational/convergent.
///
/// `CollocateProductsIsThreadIndependent` / `IntegrateProductsIsThreadIndependent`
/// assert bitwise equality across OpenMP widths; see thread_width_helpers.h
/// for why `==` on doubles is deliberate.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"

#include "cpu/gpw/internal/thread_width_helpers.h"

using ATV::cpu::electronic::KPoint;
using ATV::cpu::gpw::build_products;
using ATV::cpu::gpw::collocate_products;
using ATV::cpu::gpw::collocate_products_cells;
using ATV::cpu::gpw::GridBasisFunction;
using ATV::cpu::gpw::GridPrimitive;
using ATV::cpu::gpw::integrate_products;
using ATV::cpu::gpw::integrate_products_cells;
using ATV::cpu::gpw::make_multigrid;
using ATV::cpu::gpw::MultiGrid;
using ATV::cpu::gpw::multigrid_collocate_rho;
using ATV::cpu::gpw::multigrid_collocate_rho_cells;
using ATV::cpu::gpw::multigrid_integrate_veff;
using ATV::cpu::gpw::multigrid_integrate_veff_cells;
using ATV::cpu::gpw::ProductSet;
using ATV::cpu::gpw::prolong_trilinear;
using ATV::cpu::gpw::restrict_transpose;
using ATV::cpu::gpw::UniformGrid;

namespace
{
GridBasisFunction s_gauss(double alpha, double cx, double cy, double cz)
{
    GridPrimitive p;
    p.alpha = alpha;
    p.center[0] = cx;
    p.center[1] = cy;
    p.center[2] = cz;
    p.coeff = 1.0;
    return {p};
}

// Two s Gaussians in a small periodic cell: products reach several image
// cells (the multi-k phase regime) while windows stay unit-test sized.
// Combined exponents p ∈ {0.7, 1.15, 1.6} split across a (60, 12) Ry
// two-level ladder: need = rel·p puts the diffuse 0.7 pair on the coarse
// 12 Ry level and the rest on the fine level — both levels populated.
std::vector<GridBasisFunction> cells_toy_basis(double L)
{
    GridPrimitive p1;
    p1.alpha = 0.35;
    p1.center[0] = 0.25 * L;
    p1.center[1] = 0.40 * L;
    p1.center[2] = 0.30 * L;
    p1.coeff = 1.0;
    GridPrimitive p2 = p1;
    p2.alpha = 0.80;
    p2.center[0] = 0.70 * L;
    p2.center[1] = 0.55 * L;
    p2.center[2] = 0.65 * L;
    p2.coeff = 0.8;
    return {GridBasisFunction{p1}, GridBasisFunction{p2}};
}

std::vector<double> cells_rand(std::size_t n, unsigned seed)
{
    std::vector<double> v(n);
    unsigned s = seed;
    for (auto& x : v)
    {
        s = s * 1664525u + 1013904223u;
        x = (s >> 8) / 16777216.0 - 0.5;
    }
    return v;
}

/// @brief `cells_rand(nb*nb, seed)` symmetrized: a density-matrix weight.
std::vector<double> symmetric_rand(int nb, unsigned seed)
{
    std::vector<double> P = cells_rand(static_cast<std::size_t>(nb) * nb, seed);
    for (int i = 0; i < nb; ++i)
    {
        for (int j = 0; j < i; ++j)
        {
            const double s = 0.5 * (P[static_cast<std::size_t>(i) * nb + j] + P[static_cast<std::size_t>(j) * nb + i]);
            P[static_cast<std::size_t>(i) * nb + j] = s;
            P[static_cast<std::size_t>(j) * nb + i] = s;
        }
    }
    return P;
}

/// @brief The two-level (60, 12) Ry ladder on a 6 Bohr cube with the
///        periodic products of `cells_toy_basis`.
struct CellsToyCase
{
    double cell[3] = {6.0, 6.0, 6.0};
    MultiGrid mg;
    std::vector<GridBasisFunction> basis;
    int nb = 0;
    ProductSet ps;

    CellsToyCase()
        : mg(make_multigrid(cell, 60.0, 2, 5.0)), basis(cells_toy_basis(6.0)), nb(static_cast<int>(basis.size())),
          ps(build_products(mg, basis, cell, 12.0, 1e-12, /*periodic=*/true))
    {
    }
};

/// @brief Single-level grid shared by the product D-stack path and the
///        pre-summed χ^k path at one κ, with a Hermitian P_k (nonzero
///        imaginary off-diagonals), the per-cell phases e^{−2πi κ·t} and the
///        real D stack built from them.
struct KpointPhaseCase
{
    double cell[3] = {6.0, 6.0, 6.0};
    MultiGrid mg;
    std::vector<GridBasisFunction> basis;
    int nb = 0;
    ProductSet ps;
    std::vector<KPoint> kpts;
    ATV::cpu::gpw::internal::KpointBasisGrid kbg;
    ATV::cpu::gpw::internal::CplxMatrix P;
    std::vector<std::complex<double>> phase;
    std::vector<std::vector<double>> D;

    KpointPhaseCase()
        : mg(make_multigrid(cell, 60.0, 1)), basis(cells_toy_basis(6.0)), nb(static_cast<int>(basis.size())),
          ps(build_products(mg, basis, cell, 60.0, 1e-12, /*periodic=*/true)), kpts(1)
    {
        using Cplx = std::complex<double>;
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        kpts[0].frac[0] = 0.25;
        kpts[0].frac[1] = -0.5;
        kpts[0].frac[2] = 0.125;
        kpts[0].weight = 1.0;
        kbg = ATV::cpu::gpw::internal::build_kpoint_basis_grid(mg.levels[0], basis, kpts, 1e-12);
        P = xt::zeros<Cplx>({nb, nb});
        P(0, 0) = 0.9;
        P(1, 1) = 0.4;
        P(0, 1) = Cplx(0.3, 0.2);
        P(1, 0) = std::conj(P(0, 1));
        phase.resize(ps.cells.size());
        D.assign(ps.cells.size(), std::vector<double>(static_cast<std::size_t>(nb) * nb));
        for (std::size_t c = 0; c < ps.cells.size(); ++c)
        {
            const auto& t = ps.cells[c];
            const double arg = -kTwoPi * (kpts[0].frac[0] * t[0] + kpts[0].frac[1] * t[1] + kpts[0].frac[2] * t[2]);
            phase[c] = Cplx(std::cos(arg), std::sin(arg));
        }
        ATV::cpu::gpw::internal::accumulate_bloch_density_stack(P, kpts[0].weight, phase, D);
    }
};

/// @brief sin(2π·7·z/n_z) sampled on a grid: the highest sine mode of an odd
///        15-point coarse axis.
std::vector<double> highest_sine_mode(const UniformGrid& grid)
{
    std::vector<double> values(grid.npts());
    for (long i = 0; i < grid.npts(); ++i)
        values[i] = std::sin(2 * M_PI * 7 * (i % grid.n[2]) / grid.n[2]);
    return values;
}
} // namespace

namespace thr = atv_test::gpw;

TEST(Multigrid, MultigridDensityCenterGradientRetainsWrappedDensityTails)
{
    using namespace ATV::cpu::gpw;
    const double cell[3] = {8, 8, 8};
    const double alpha = 0.6;
    const double center = 0.3;
    const double k = 2 * M_PI / cell[0];
    const double norm = std::pow(M_PI / (2 * alpha), 1.5);
    for (int angular : {0, 1, 2})
    {
        // Fourier transform of x^(2l) exp(-2 alpha x^2), l=0,1,2.
        const double moments[3] = {1, 1 / (4 * alpha), 3 / (16 * alpha * alpha)};
        const double fourier[3] = {1, 1 / (4 * alpha) - k * k / (16 * alpha * alpha),
                                   3 / (16 * alpha * alpha) - 3 * k * k / (32 * std::pow(alpha, 3)) +
                                       std::pow(k, 4) / (256 * std::pow(alpha, 4))};
        const double expected = norm * k * std::exp(-k * k / (8 * alpha)) * std::cos(k * center) * fourier[angular];
        std::vector<GridBasisFunction> basis = {s_gauss(alpha, center, 4, 4)};
        basis[0][0].l[0] = angular;
        for (int levels : {1, 2})
        {
            const auto mg = make_multigrid(cell, 100, levels, 5);
            const auto products = build_products(mg, basis, cell, 20, 1e-12, false, false, true);
            const auto& grid = mg.levels[0];
            std::vector<double> potential(grid.npts());
            for (long i = 0; i < grid.npts(); ++i)
            {
                double point[3];
                grid.point(i, point);
                potential[i] = std::sin(k * point[0]);
            }
            const auto density = multigrid_collocate_rho(mg, products, 1, {1}, 1e-12);
            EXPECT_NEAR(std::accumulate(density.begin(), density.end(), 0.0) * grid.weight(), norm * moments[angular],
                        1e-9);
            const auto gradient =
                internal::multigrid_density_center_gradient(mg, products, 1, {1}, potential, {0}, 1, 1e-12);
            EXPECT_NEAR(gradient[0][0], expected, 1e-9);
            EXPECT_NEAR(gradient[0][1], 0, 1e-9);
            EXPECT_NEAR(gradient[0][2], 0, 1e-9);
        }
    }
}

TEST(Multigrid, MultigridDensityCenterGradientClipsIsolatedTail)
{
    using namespace ATV::cpu::gpw;
    const double cell[3] = {4, 4, 4};
    const auto mg = make_multigrid(cell, 50, 1);
    const auto products = build_products(mg, {s_gauss(0.5, 0.2, 2, 2)}, cell, 50, 1e-12, false);
    ASSERT_EQ(products.cells.size(), 1u);
    ASSERT_FALSE(products.by_level.front().empty());
    ASSERT_FALSE(products.tasks_by_level.front().empty());
    EXPECT_FALSE(products.tasks_by_level.front().front().geometry.periodic);
    const auto& grid = mg.levels.front();
    std::vector<double> potential(grid.npts());
    double expected = 0;
    for (long i = 0; i < grid.npts(); ++i)
    {
        double r[3];
        grid.point(i, r);
        double x = r[0] - 0.2;
        double y = r[1] - 2;
        double z = r[2] - 2;
        potential[i] = r[0];
        expected += potential[i] * 2 * x * std::exp(-x * x - y * y - z * z);
    }
    const auto gradient = internal::multigrid_density_center_gradient(mg, products, 1, {1}, potential, {0}, 1, 1e-12);
    EXPECT_NEAR(gradient[0][0], expected * grid.weight(), 1e-12);
}

TEST(Multigrid, MultigridDensityCenterGradientRejectsInvalidShapesAndOwners)
{
    using namespace ATV::cpu::gpw;
    const double cell[3] = {8, 8, 8};
    const auto mg = make_multigrid(cell, 50, 1);
    const auto products = build_products(mg, {s_gauss(0.6, 4, 4, 4)}, cell, 50, 1e-12, false);
    const std::vector<double> potential(mg.levels[0].npts(), 1);
    EXPECT_THROW(internal::multigrid_density_center_gradient(mg, products, 1, {}, potential, {0}, 1, 1e-12),
                 std::invalid_argument);
    EXPECT_THROW(internal::multigrid_density_center_gradient(mg, products, 1, {1}, potential, {-1}, 1, 1e-12),
                 std::invalid_argument);
    EXPECT_THROW(internal::multigrid_density_center_gradient(mg, products, 1, {1}, potential, {1}, 1, 1e-12),
                 std::invalid_argument);
}

// ngrids=1 -> a single grid at CUTOFF (the unchanged default path).
TEST(Multigrid, MakeMultigridSingleLevelIsCutoffGrid)
{
    const double cell[3] = {10.0, 12.0, 14.0};
    MultiGrid mg = make_multigrid(cell, 320.0, 1);
    ASSERT_EQ(mg.levels.size(), 1u);
    EXPECT_DOUBLE_EQ(mg.level_cutoff_ry[0], 320.0);
}

TEST(Multigrid, MakeMultigridBuildsGeometricLadder)
{
    const double cell[3] = {10.0, 12.0, 14.0};
    const auto mg = make_multigrid(cell, 324.0, 4);
    EXPECT_EQ(mg.level_cutoff_ry, (std::vector<double>{324, 108, 36, 12}));
    ASSERT_EQ(mg.levels.size(), 4u);
    EXPECT_LT(mg.levels.back().n[0], mg.levels.front().n[0]);
    const auto custom = make_multigrid(cell, 320.0, 3, 2.5);
    EXPECT_EQ(custom.level_cutoff_ry, (std::vector<double>{320, 128, 51.2}));
}

TEST(Multigrid, MakeMultigridDefaultLadderMatchesCp2kFftDimensions)
{
    const double cell[3] = {12, 11, 10};
    const auto mg = make_multigrid(cell, 384, 3);
    const int dimensions[][3] = {{75, 72, 64}, {45, 40, 40}, {25, 24, 24}};
    ASSERT_EQ(mg.levels.size(), 3u);
    for (int level = 0; level < 3; ++level)
    {
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(mg.levels[level].n[d], dimensions[level][d]);
    }
}

TEST(Multigrid, MakeMultigridMatchesCp2kCommensurateDimensions)
{
    const double cell[3] = {12, 11, 9.4};
    const auto mg = make_multigrid(cell, 384, 3, 2.5, {}, true);
    EXPECT_EQ(mg.level_cutoff_ry, (std::vector<double>{384, 96, 24}));
    const int dimensions[][3] = {{80, 72, 60}, {40, 36, 30}, {20, 18, 15}};
    ASSERT_EQ(mg.levels.size(), 3u);
    for (int l = 0; l < 3; ++l)
    {
        for (int d = 0; d < 3; ++d)
        {
            EXPECT_EQ(mg.levels[l].n[d], dimensions[l][d]);
            EXPECT_EQ(mg.levels[l].L[d], cell[d]);
        }
    }
    const auto single = make_multigrid(cell, 384, 1, 3, {}, true);
    EXPECT_EQ(single.levels.front().n[0], 75);
}

TEST(Multigrid, MakeMultigridRejectsUnavailableCommensurateGrids)
{
    const double cell[3] = {12, 11, 10};
    const double manual[] = {96, 24};
    EXPECT_THROW(make_multigrid(cell, 384, 3, 3, manual, true), std::invalid_argument);
    EXPECT_THROW(make_multigrid(cell, 384, 11, 3, {}, true), std::invalid_argument);
}

TEST(Multigrid, MakeMultigridKeepsEachManualSubgridCutoff)
{
    const double cell[3] = {12, 11, 10};
    const double subgrid[] = {144, 72};
    const auto mg = make_multigrid(cell, 384, 3, 3.0, subgrid);
    EXPECT_EQ(mg.level_cutoff_ry, (std::vector<double>{384, 144, 72}));
    ASSERT_EQ(mg.levels.size(), 3u);
    const auto coarse = ATV::cpu::gpw::make_uniform_grid(cell, 72);
    for (int d = 0; d < 3; ++d)
        EXPECT_EQ(mg.levels[2].n[d], coarse.n[d]);
}

TEST(Multigrid, MakeMultigridRejectsInvalidManualSubgrids)
{
    const double cell[3] = {12, 11, 10};
    for (const std::vector<double>& levels : std::vector<std::vector<double>>{
             {144}, {144, 144}, {72, 144}, {480, 144}, {144, 0}, {144, std::numeric_limits<double>::quiet_NaN()}})
    {
        EXPECT_THROW(make_multigrid(cell, 384, 3, 3.0, levels), std::invalid_argument);
    }
}

TEST(Multigrid, MakeMultigridSingleLevelIgnoresFiniteProgressionFactor)
{
    const double cell[3] = {12.0, 11.0, 10.0};
    const auto reference = make_multigrid(cell, 80.0, 1);
    for (double factor : {0.0, 0.5, 1.0})
    {
        const auto grid = make_multigrid(cell, 80.0, 1, factor);
        ASSERT_EQ(grid.levels.size(), 1u);
        EXPECT_EQ(grid.level_cutoff_ry, reference.level_cutoff_ry);
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(grid.levels[0].n[d], reference.levels[0].n[d]);
    }
}

TEST(Multigrid, MakeMultigridRejectsInvalidProgressionFactor)
{
    const double cell[3] = {10.0, 12.0, 14.0};
    for (double factor :
         {0.0, 0.5, 1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(make_multigrid(cell, 320.0, 3, factor), std::invalid_argument);
}

TEST(Multigrid, BuildProductsLevelIncludesCp2kCutoffTolerance)
{
    const double cell[3] = {8, 8, 8};
    const auto mg = make_multigrid(cell, 96, 2, 2);
    const double rel = 24;
    for (double excess_ry : {1.5e-6, 2.5e-6})
    {
        const auto basis = s_gauss((48 + excess_ry) / (2 * rel), 4, 4, 4);
        const auto products = build_products(mg, {basis}, cell, rel, 1e-12, false);
        EXPECT_EQ(products.by_level[0].size(), excess_ry > 2e-6 ? 1u : 0u);
        EXPECT_EQ(products.by_level[1].size(), excess_ry > 2e-6 ? 0u : 1u);
    }
}

TEST(Multigrid, BuildProductsWithNonpositiveRelativeCutoffUsesCoarsestGrid)
{
    const double cell[3] = {12, 11, 10};
    const auto mg = make_multigrid(cell, 384, 3, 2);
    const std::vector<GridBasisFunction> basis{s_gauss(20, 4, 4, 4), s_gauss(0.5, 4, 4, 4)};
    for (double rel : {0.0, -1.0})
    {
        const auto products = build_products(mg, basis, cell, rel, 1e-12, false);
        ASSERT_EQ(products.by_level.size(), 3u);
        EXPECT_TRUE(products.by_level[0].empty());
        EXPECT_TRUE(products.by_level[1].empty());
        EXPECT_FALSE(products.by_level[2].empty());
    }
}

// THE property: restrict == transpose of prolong w.r.t. the grid inner products.
// <V_fine, prolong(g)>_fine == <restrict(V_fine), g>_coarse for random V,g.
TEST(Multigrid, RestrictTransposeIsAdjointOfProlongTrilinear)
{
    const double cell[3] = {8.0, 9.0, 10.0};
    UniformGrid fine = ATV::cpu::gpw::make_uniform_grid(cell, 200.0);
    UniformGrid coarse = ATV::cpu::gpw::make_uniform_grid(cell, 50.0);

    // Deterministic pseudo-random fields.
    auto fill = [](long n, unsigned seed) {
        std::vector<double> v(static_cast<std::size_t>(n));
        unsigned s = seed;
        for (auto& x : v)
        {
            s = s * 1664525u + 1013904223u;
            x = (s >> 8) / 16777216.0 - 0.5;
        }
        return v;
    };
    std::vector<double> V = fill(fine.npts(), 7u);
    std::vector<double> g = fill(coarse.npts(), 13u);

    std::vector<double> Pg = prolong_trilinear(coarse, fine, g, /*periodic=*/true);
    std::vector<double> RV = restrict_transpose(fine, coarse, V, /*periodic=*/true);

    // Integration inner products (sum w * a * b).
    double lhs = 0.0; // <V, Pg>_fine
    for (long i = 0; i < fine.npts(); ++i)
        lhs += fine.weight() * V[i] * Pg[i];
    double rhs = 0.0; // <RV, g>_coarse
    for (long i = 0; i < coarse.npts(); ++i)
        rhs += coarse.weight() * RV[i] * g[i];

    EXPECT_NEAR(lhs, rhs, 1e-9 * (std::abs(lhs) + 1.0)) << "restrict is not the exact adjoint of prolong";
}

// Prolongation of a constant field is exact (partition of unity).
TEST(Multigrid, ProlongTrilinearReproducesConstantField)
{
    const double cell[3] = {8.0, 8.0, 8.0};
    UniformGrid fine = ATV::cpu::gpw::make_uniform_grid(cell, 200.0);
    UniformGrid coarse = ATV::cpu::gpw::make_uniform_grid(cell, 50.0);
    std::vector<double> g(static_cast<std::size_t>(coarse.npts()), 2.5);
    auto Pg = prolong_trilinear(coarse, fine, g, true);
    for (double v : Pg)
        EXPECT_NEAR(v, 2.5, 1e-10);
}

using ATV::cpu::gpw::prolong_fft;
using ATV::cpu::gpw::restrict_fft;

namespace
{
std::vector<double> fill_rand(long n, unsigned seed)
{
    std::vector<double> v(static_cast<std::size_t>(n));
    unsigned s = seed;
    for (auto& x : v)
    {
        s = s * 1664525u + 1013904223u;
        x = (s >> 8) / 16777216.0 - 0.5;
    }
    return v;
}
} // namespace

// THE load-bearing property for the FFT transfer: restrict_fft is the EXACT
// adjoint of prolong_fft w.r.t. the grid integration inner products.
// <V_fine, prolong_fft(g)>_fine == <restrict_fft(V_fine), g>_coarse.
TEST(Multigrid, RestrictFftIsAdjointOfProlongFft)
{
    const double cell[3] = {8.0, 9.0, 10.0};
    UniformGrid fine = ATV::cpu::gpw::make_uniform_grid(cell, 200.0);
    UniformGrid coarse = ATV::cpu::gpw::make_uniform_grid(cell, 50.0);

    std::vector<double> V = fill_rand(fine.npts(), 7u);
    std::vector<double> g = fill_rand(coarse.npts(), 13u);

    std::vector<double> Pg = prolong_fft(coarse, fine, g, /*periodic=*/true);
    std::vector<double> RV = restrict_fft(fine, coarse, V, /*periodic=*/true);

    double lhs = 0.0; // <V, Pg>_fine
    for (long i = 0; i < fine.npts(); ++i)
        lhs += fine.weight() * V[i] * Pg[i];
    double rhs = 0.0; // <RV, g>_coarse
    for (long i = 0; i < coarse.npts(); ++i)
        rhs += coarse.weight() * RV[i] * g[i];

    EXPECT_NEAR(lhs, rhs, 1e-9 * (std::abs(lhs) + 1.0)) << "restrict_fft is not the exact adjoint of prolong_fft";
}

// Mass conservation: ∫prolong(f) dr == ∫f dr (spectral interpolation preserves
// the G=0 mode), i.e. sum(Pf)*w_fine == sum(f)*w_coarse.
TEST(Multigrid, ProlongFftConservesMass)
{
    const double cell[3] = {8.0, 9.0, 10.0};
    UniformGrid fine = ATV::cpu::gpw::make_uniform_grid(cell, 200.0);
    UniformGrid coarse = ATV::cpu::gpw::make_uniform_grid(cell, 50.0);

    std::vector<double> f = fill_rand(coarse.npts(), 21u);
    std::vector<double> Pf = prolong_fft(coarse, fine, f, /*periodic=*/true);

    double m_coarse = 0.0;
    for (double v : f)
        m_coarse += v;
    m_coarse *= coarse.weight();
    double m_fine = 0.0;
    for (double v : Pf)
        m_fine += v;
    m_fine *= fine.weight();

    EXPECT_NEAR(m_fine, m_coarse, 1e-9 * (std::abs(m_coarse) + 1.0)) << "prolong_fft does not conserve mass";
}

// Exactness: a band-limited cosine resolvable on the coarse grid is reproduced
// EXACTLY at the fine grid points (this is what trilinear cannot do).
TEST(Multigrid, ProlongFftReproducesBandLimitedCosine)
{
    const double cell[3] = {8.0, 9.0, 10.0};
    UniformGrid fine = ATV::cpu::gpw::make_uniform_grid(cell, 200.0);
    UniformGrid coarse = ATV::cpu::gpw::make_uniform_grid(cell, 50.0);

    // A few low-frequency modes well below the coarse Nyquist along each axis.
    auto field = [&](const double r[3]) {
        const double kx = 2.0 * M_PI / cell[0];
        const double ky = 2.0 * M_PI / cell[1];
        const double kz = 2.0 * M_PI / cell[2];
        return 0.3 + 0.7 * std::cos(kx * r[0]) * std::cos(2.0 * ky * r[1]) + 0.5 * std::sin(kz * r[2]);
    };
    std::vector<double> fc(static_cast<std::size_t>(coarse.npts()));
    for (long i = 0; i < coarse.npts(); ++i)
    {
        double r[3];
        coarse.point(i, r);
        fc[static_cast<std::size_t>(i)] = field(r);
    }
    std::vector<double> Pf = prolong_fft(coarse, fine, fc, /*periodic=*/true);
    double max_err = 0.0;
    for (long i = 0; i < fine.npts(); ++i)
    {
        double r[3];
        fine.point(i, r);
        max_err = std::max(max_err, std::abs(Pf[static_cast<std::size_t>(i)] - field(r)));
    }
    EXPECT_LT(max_err, 1e-8) << "band-limited field not reproduced at fine points";
}
// An odd grid has distinct +m and -m bins at its highest frequency.
TEST(Multigrid, ProlongFftRetainsHighestSineModeOfOddCoarseGrid)
{
    const UniformGrid coarse{{4, 4, 15}, {4, 4, 9.4}};
    const UniformGrid fine{{8, 8, 30}, {4, 4, 9.4}};
    const auto coarse_values = highest_sine_mode(coarse);
    const auto fine_values = highest_sine_mode(fine);
    const auto up = prolong_fft(coarse, fine, coarse_values, true);
    double up_error = 0.0;
    for (std::size_t i = 0; i < up.size(); ++i)
        up_error = std::max(up_error, std::abs(up[i] - fine_values[i]));
    EXPECT_LT(up_error, 1e-12);
}

// The z Nyquist cosine splits into two traveling waves. In the packed
// transform the negative z branch is stored at the opposite x frequency.
TEST(Multigrid, RestrictFftGathersBothNyquistBranches)
{
    const UniformGrid coarse{{5, 3, 6}, {5, 3, 6}};
    const UniformGrid fine{{5, 3, 11}, {5, 3, 6}};
    std::vector<double> wave(fine.npts());
    for (long i = 0; i < fine.npts(); ++i)
    {
        double r[3];
        fine.point(i, r);
        wave[i] = std::sin(2 * M_PI * r[0] / 5 + M_PI * r[2]);
    }
    const auto restricted = restrict_fft(fine, coarse, wave, true);
    for (long i = 0; i < coarse.npts(); ++i)
    {
        double r[3];
        coarse.point(i, r);
        EXPECT_NEAR(restricted[i], 0.5 * std::sin(2 * M_PI * r[0] / 5) * std::cos(M_PI * r[2]), 1e-12);
    }
}

TEST(Multigrid, RestrictFftRetainsHighestSineModeOfOddCoarseGrid)
{
    const UniformGrid coarse{{4, 4, 15}, {4, 4, 9.4}};
    const UniformGrid fine{{8, 8, 30}, {4, 4, 9.4}};
    const auto coarse_values = highest_sine_mode(coarse);
    const auto fine_values = highest_sine_mode(fine);
    const auto down = restrict_fft(fine, coarse, fine_values, true);
    double down_error = 0.0;
    for (std::size_t i = 0; i < down.size(); ++i)
        down_error = std::max(down_error, std::abs(down[i] - coarse_values[i]));
    EXPECT_LT(down_error, 1e-12);
}

// ── Bloch image-cell product machinery (multi-k multigrid) ──────────────────

// The image-cell index is a faithful inverse map: cells[] is sorted + unique,
// every product's tcell points at its own ket shift, and a diffuse periodic
// basis populates more than the home cell.
TEST(Multigrid, BuildProductsImageCellIndexIsConsistent)
{
    const double cell[3] = {6.0, 6.0, 6.0};
    MultiGrid mg = make_multigrid(cell, 60.0, 2, 5.0);
    const auto basis = cells_toy_basis(cell[0]);
    const ProductSet ps = build_products(mg, basis, cell, 12.0, 1e-12, /*periodic=*/true);

    ASSERT_GT(ps.cells.size(), 1u) << "diffuse periodic products stayed home";
    for (std::size_t c = 1; c < ps.cells.size(); ++c)
        EXPECT_LT(ps.cells[c - 1], ps.cells[c]) << "cells not sorted/unique";
    std::vector<ATV::cpu::gpw::GridProduct> group;
    for (std::size_t level = 0; level < ps.by_level.size(); ++level)
    {
        std::size_t count = 0;
        for (const auto& task : ps.tasks_by_level[level])
        {
            ASSERT_EQ(static_cast<std::size_t>(task.beg), count);
            task.expand(ps.by_level[level], ps.prims, group);
            for (const auto& prod : group)
            {
                ASSERT_GE(prod.tcell, 0);
                ASSERT_LT(static_cast<std::size_t>(prod.tcell), ps.cells.size());
                const auto& t = ps.cells[static_cast<std::size_t>(prod.tcell)];
                const auto& pair = ps.by_level[level].at(count++);
                EXPECT_EQ(prod.ua, pair.ua);
                EXPECT_EQ(prod.ub, pair.ub);
                for (int d = 0; d < 3; ++d)
                {
                    EXPECT_EQ(t[d], prod.t[d]);
                    EXPECT_EQ(prod.la[d], ps.prims.at(pair.ua).l[d]);
                    EXPECT_EQ(prod.lb[d], ps.prims.at(pair.ub).l[d]);
                }
            }
        }
        EXPECT_EQ(count, ps.by_level[level].size());
    }
}

// Γ reduction: a uniform per-cell stack (every D[c] the same P) reproduces the
// single-density collocation exactly.
TEST(Multigrid, CollocateProductsCellsWithUniformStackReducesToGamma)
{
    const CellsToyCase t;
    const auto& mg = t.mg;
    const auto& ps = t.ps;
    const int nb = t.nb;
    const std::vector<double> P = symmetric_rand(nb, 3u);
    const std::vector<std::vector<double>> D(ps.cells.size(), P);

    // Both levels must actually hold products, or the loop tests nothing.
    ASSERT_EQ(mg.levels.size(), 2u);
    ASSERT_GT(ps.by_level[0].size(), 0u);
    ASSERT_GT(ps.by_level[1].size(), 0u);

    for (std::size_t l = 0; l < mg.levels.size(); ++l)
    {
        const auto rho_gamma =
            collocate_products(mg.levels[l], ps.by_level[l], ps.tasks_by_level[l], ps.prims, ps.contribs, nb, P, 1e-12);
        const auto rho_cells = collocate_products_cells(mg.levels[l], ps.by_level[l], ps.tasks_by_level[l], ps.prims,
                                                        ps.contribs, nb, D, 1e-12);
        ASSERT_EQ(rho_gamma.size(), rho_cells.size());
        // Uniform D-stack must match the Γ product path mathematically; FP
        // reduction order across the two kernels can differ by a few ulps, so
        // match the integrate check (1e-12 relative), not bit-identical
        // equality.
        for (std::size_t g = 0; g < rho_gamma.size(); ++g)
            ASSERT_NEAR(rho_gamma[g], rho_cells[g], 1e-12 * (std::abs(rho_gamma[g]) + 1.0));
    }
}

// Γ reduction: the cell-summed per-cell integration reproduces the
// single-density integration exactly.
TEST(Multigrid, IntegrateProductsCellsSummedOverCellsReducesToGamma)
{
    const CellsToyCase t;
    const auto& mg = t.mg;
    const auto& ps = t.ps;
    const int nb = t.nb;

    ASSERT_EQ(mg.levels.size(), 2u);
    ASSERT_GT(ps.by_level[0].size(), 0u);
    ASSERT_GT(ps.by_level[1].size(), 0u);

    for (std::size_t l = 0; l < mg.levels.size(); ++l)
    {
        const auto V_r = cells_rand(static_cast<std::size_t>(mg.levels[l].npts()), 11u);
        const auto V_gamma = integrate_products(mg.levels[l], ps.by_level[l], ps.tasks_by_level[l], ps.prims,
                                                ps.contribs, nb, V_r, 1e-12);
        std::vector<std::vector<double>> V_cells(ps.cells.size(),
                                                 std::vector<double>(static_cast<std::size_t>(nb) * nb));
        integrate_products_cells(mg.levels[l], ps.by_level[l], ps.tasks_by_level[l], ps.prims, ps.contribs, nb, V_r,
                                 V_cells, 1e-12);
        for (std::size_t e = 0; e < V_gamma.size(); ++e)
        {
            double s = 0.0;
            for (const auto& Vc : V_cells)
                s += Vc[e];
            EXPECT_NEAR(s, V_gamma[e], 1e-12 * (std::abs(V_gamma[e]) + 1.0));
        }
    }
}

// THE property: the per-cell integration is the exact transpose of the
// per-cell collocation — Σ_g w·V(g)·ρ_D(g) == Σ_c <D_c, V_t_c>_F for an
// arbitrary per-cell stack D (what keeps the multi-k multigrid SCF
// variational).
TEST(Multigrid, IntegrateProductsCellsIsAdjointOfCollocateProductsCells)
{
    const double cell[3] = {6.0, 6.0, 6.0};
    MultiGrid mg = make_multigrid(cell, 60.0, 2, 5.0);
    const auto basis = cells_toy_basis(cell[0]);
    const int nb = static_cast<int>(basis.size());
    for (bool screened : {false, true})
    {
        const ProductSet ps = build_products(mg, basis, cell, 12.0, 1e-12,
                                             /*periodic=*/true, screened);
        const std::size_t nn = static_cast<std::size_t>(nb) * nb;

        std::vector<std::vector<double>> D;
        D.reserve(ps.cells.size());
        for (std::size_t c = 0; c < ps.cells.size(); ++c)
            D.push_back(cells_rand(nn, 17u + static_cast<unsigned>(c)));

        double lhs = 0.0;
        double rhs = 0.0;
        for (std::size_t l = 0; l < mg.levels.size(); ++l)
        {
            const auto V_r = cells_rand(static_cast<std::size_t>(mg.levels[l].npts()), 23u);
            const auto rho = collocate_products_cells(mg.levels[l], ps.by_level[l], ps.tasks_by_level[l], ps.prims,
                                                      ps.contribs, nb, D, 1e-12);
            for (std::size_t g = 0; g < rho.size(); ++g)
                lhs += mg.levels[l].weight() * V_r[g] * rho[g];
            std::vector<std::vector<double>> Vt(ps.cells.size(),
                                                std::vector<double>(static_cast<std::size_t>(nb) * nb));
            integrate_products_cells(mg.levels[l], ps.by_level[l], ps.tasks_by_level[l], ps.prims, ps.contribs, nb, V_r,
                                     Vt, 1e-12);
            if (screened)
            {
                auto full = ps.tasks_by_level[l];
                for (auto& task : full)
                {
                    task.transposed = false;
                    task.transpose_cell = -1;
                }
                std::vector<std::vector<double>> unfolded(ps.cells.size(),
                                                          std::vector<double>(static_cast<std::size_t>(nb) * nb));
                integrate_products_cells(mg.levels[l], ps.by_level[l], full, ps.prims, ps.contribs, nb, V_r, unfolded,
                                         1e-12);
                for (std::size_t c = 0; c < ps.cells.size(); ++c)
                {
                    for (std::size_t e = 0; e < nn; ++e)
                        EXPECT_NEAR(Vt[c][e], unfolded[c][e], 1e-10);
                }
            }
            for (std::size_t c = 0; c < ps.cells.size(); ++c)
            {
                for (std::size_t e = 0; e < nn; ++e)
                    rhs += D[c][e] * Vt[c][e];
            }
        }
        EXPECT_NEAR(lhs, rhs, 1e-8 * (std::abs(lhs) + 1.0))
            << "per-cell integrate is not the transpose of per-cell collocate";
    }
}

// For k along x, all transverse translations have the same phase.
// Distinct longitudinal phases in the second row must survive even when
// the first row is constant. The adjoint adds every member exactly once.
TEST(Multigrid, GroupImagesPreservesTheBlochPhaseSum)
{
    using namespace ATV::cpu::gpw;
    const double cell[3] = {7, 8, 9};
    const auto mg = make_multigrid(cell, 60, 2);
    const std::vector<GridBasisFunction> basis{s_gauss(0.6, 0.6, 4, 4), s_gauss(0.9, 6.1, 4, 4)};
    auto ps = build_products(mg, basis, cell, 20, 1e-12, true, true);
    const std::vector<KPoint> points{{{0, 0, 0}, 0.5}, {{0.23, 0, 0}, 0.5}};
    const auto original = internal::build_bloch_cell_phases(points, ps.cells);
    auto phases = original;
    ps.group_images(phases, basis);
    ASSERT_GT(ps.matrix_count(), 1u);
    ASSERT_LT(ps.matrix_count(), ps.cells.size());
    for (std::size_t k = 0; k < points.size(); ++k)
    {
        ASSERT_EQ(phases[k].size(), ps.matrix_count());
        for (std::size_t c = 0; c < ps.cells.size(); ++c)
            EXPECT_EQ(phases[k][ps.image_group[c]], original[k][c]);
    }
    const auto potential = cells_rand(mg.levels.front().npts(), 31u);
    const auto full = multigrid_integrate_veff_cells(mg, ps, 2, potential, 1e-12, ImageResolution::individual);
    const thr::WidthRestorer restore;
    thr::set_width(1);
    const auto grouped = multigrid_integrate_veff_cells(mg, ps, 2, potential, 1e-12);
    for (const int width : thr::kWidths)
    {
        thr::set_width(width);
        EXPECT_EQ(grouped, multigrid_integrate_veff_cells(mg, ps, 2, potential, 1e-12));
    }
    ASSERT_EQ(full.size(), ps.cells.size());
    ASSERT_EQ(grouped.size(), ps.matrix_count());
    for (std::size_t k = 0; k < points.size(); ++k)
    {
        const auto expected = internal::phase_bloch_potential(2, full, original[k]);
        const auto actual = internal::phase_bloch_potential(2, grouped, phases[k]);
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_NEAR(std::abs(expected.data()[i] - actual.data()[i]), 0, 1e-12);
    }
}

TEST(Multigrid, MultigridDensityCenterGradientCellsMatchesDisplacedProductDensity)
{
    using namespace ATV::cpu::gpw;
    using namespace ATV::cpu::gpw::internal;
    const double cell[3] = {7, 8, 9};
    constexpr double eps = 1e-12;
    const auto mg = make_multigrid(cell, 60, 2);
    const auto& grid = mg.levels.front();
    const std::vector<KPoint> points{{{0.23, 0, 0}, 1.0}};
    using Cplx = std::complex<double>;
    const CplxMatrix P{{Cplx(0.9), Cplx(0.3, 0.2)}, {Cplx(0.3, -0.2), Cplx(0.4)}};
    std::vector<double> potential(grid.npts());
    for (long g = 0; g < grid.npts(); ++g)
    {
        double r[3];
        grid.point(g, r);
        potential[g] = std::sin(2 * M_PI * r[0] / cell[0]);
    }
    auto sample = [&](double displacement) {
        auto products =
            build_products(mg, {s_gauss(0.6, 0.6 + displacement, 4, 4), s_gauss(0.9, 6.1, 4, 4)}, cell, 20, eps, true);
        const auto phases = build_bloch_cell_phases(points, products.cells);
        std::vector<std::vector<double>> D(products.cells.size(), std::vector<double>(4));
        accumulate_bloch_density_stack(P, 1.0, phases.front(), D);
        return std::pair{std::move(products), std::move(D)};
    };
    auto energy = [&](double displacement) {
        const auto [products, D] = sample(displacement);
        const auto rho = multigrid_collocate_rho_cells(mg, products, 2, D, eps);
        return grid.weight() * std::inner_product(rho.begin(), rho.end(), potential.begin(), 0.0);
    };
    const auto [products, D] = sample(0.0);
    ASSERT_GT(products.cells.size(), 1u);
    const auto gradient = multigrid_density_center_gradient_cells(mg, products, 2, D, potential, {0, 1}, 2, eps);
    constexpr double step = 1e-4;
    const double numerical = (energy(step) - energy(-step)) / (2 * step);
    EXPECT_NEAR(gradient[0][0], numerical, 2e-8);
}

// Phase conventions against the independent pre-summed χ^k machinery: on one
// shared grid, the D-stack product density matches collocate_density_k.
TEST(Multigrid, CollocateProductsCellsMatchesCollocateDensityK)
{
    const KpointPhaseCase k;
    const UniformGrid& grid = k.mg.levels[0];
    const auto& ps = k.ps;
    const auto rho_prod =
        collocate_products_cells(grid, ps.by_level[0], ps.tasks_by_level[0], ps.prims, ps.contribs, k.nb, k.D, 1e-12);
    std::vector<double> rho_kbg(static_cast<std::size_t>(grid.npts()), 0.0);
    ATV::cpu::gpw::internal::collocate_density_k(k.kbg, 0, k.P, 1.0, rho_kbg);
    double rho_max = 0.0;
    double rho_err = 0.0;
    for (std::size_t g = 0; g < rho_prod.size(); ++g)
    {
        rho_max = std::max(rho_max, std::abs(rho_kbg[g]));
        rho_err = std::max(rho_err, std::abs(rho_prod[g] - rho_kbg[g]));
    }
    EXPECT_LT(rho_err, 1e-7 * (rho_max + 1.0)) << "product D-stack density disagrees with collocate_density_k";
}

// The phase-summed V_t stack matches integrate_potential_k (Hermitian per k).
TEST(Multigrid, IntegrateProductsCellsPhaseSumMatchesIntegratePotentialK)
{
    using ATV::cpu::gpw::internal::CplxMatrix;
    const KpointPhaseCase k;
    const UniformGrid& grid = k.mg.levels[0];
    const auto& ps = k.ps;
    const int nb = k.nb;
    const auto V_r = cells_rand(static_cast<std::size_t>(grid.npts()), 29u);
    std::vector<std::vector<double>> Vt(ps.cells.size(), std::vector<double>(static_cast<std::size_t>(nb) * nb));
    integrate_products_cells(grid, ps.by_level[0], ps.tasks_by_level[0], ps.prims, ps.contribs, nb, V_r, Vt, 1e-12);
    const auto Vk = ATV::cpu::gpw::internal::phase_bloch_potential(nb, Vt, k.phase);
    const CplxMatrix Vk_ref = ATV::cpu::gpw::internal::integrate_potential_k(k.kbg, 0, V_r);
    for (int i = 0; i < nb; ++i)
    {
        for (int j = 0; j < nb; ++j)
        {
            EXPECT_NEAR(Vk(i, j).real(), Vk_ref(i, j).real(), 1e-7 * (std::abs(Vk_ref(i, j)) + 1.0));
            EXPECT_NEAR(Vk(i, j).imag(), Vk_ref(i, j).imag(), 1e-7 * (std::abs(Vk_ref(i, j)) + 1.0));
            EXPECT_NEAR(Vk(i, j).real(), Vk(j, i).real(), 1e-9 * (std::abs(Vk(i, j)) + 1.0));
            EXPECT_NEAR(Vk(i, j).imag(), -Vk(j, i).imag(), 1e-9 * (std::abs(Vk(i, j)) + 1.0));
        }
    }
}

// ── Multi-level MAIN product path (arch-mg-main-structural) ──────────────────
// Shared helpers `multigrid_collocate_rho*` / `multigrid_integrate_veff*` own
// the multi-level composition of every SCF path.

// Multi-level Γ collocate must equal the sum over levels written out here.
TEST(Multigrid, MultigridCollocateRhoMatchesManualLevelLoop)
{
    const CellsToyCase t;
    const auto& mg = t.mg;
    const auto& ps = t.ps;
    const int nb = t.nb;
    ASSERT_EQ(mg.levels.size(), 2u);
    ASSERT_GT(ps.by_level[0].size(), 0u);
    ASSERT_GT(ps.by_level[1].size(), 0u);

    const std::vector<double> P = symmetric_rand(nb, 5u);

    // Manual multi-level composition .
    std::vector<double> rho_manual(static_cast<std::size_t>(mg.levels[0].npts()), 0.0);
    for (std::size_t l = 0; l < mg.levels.size(); ++l)
    {
        std::vector<double> rho_l =
            collocate_products(mg.levels[l], ps.by_level[l], ps.tasks_by_level[l], ps.prims, ps.contribs, nb, P, 1e-12);
        if (l == 0)
        {
            rho_manual = std::move(rho_l);
        }
        else
        {
            const std::vector<double> up = prolong_fft(mg.levels[l], mg.levels[0], rho_l, true);
            for (std::size_t g = 0; g < rho_manual.size(); ++g)
                rho_manual[g] += up[g];
        }
    }
    const auto rho = multigrid_collocate_rho(mg, ps, nb, P, 1e-12);
    ASSERT_EQ(rho.size(), rho_manual.size());
    for (std::size_t g = 0; g < rho.size(); ++g)
        EXPECT_NEAR(rho[g], rho_manual[g], 1e-14 * (std::abs(rho_manual[g]) + 1.0));
}

// Multi-level Γ integrate must equal the hand-rolled per-level sum.
TEST(Multigrid, MultigridIntegrateVeffMatchesManualLevelLoop)
{
    const CellsToyCase t;
    const auto& mg = t.mg;
    const auto& ps = t.ps;
    const int nb = t.nb;
    ASSERT_EQ(mg.levels.size(), 2u);
    ASSERT_GT(ps.by_level[0].size(), 0u);
    ASSERT_GT(ps.by_level[1].size(), 0u);

    const auto V_r = cells_rand(static_cast<std::size_t>(mg.levels[0].npts()), 17u);
    std::vector<double> V_manual(static_cast<std::size_t>(nb) * nb, 0.0);
    for (std::size_t l = 0; l < mg.levels.size(); ++l)
    {
        std::vector<double> V_l;
        if (l == 0)
        {
            V_l = V_r;
        }
        else
        {
            V_l = restrict_fft(mg.levels[0], mg.levels[l], V_r, true);
        }
        const auto Vl = integrate_products(mg.levels[l], ps.by_level[l], ps.tasks_by_level[l], ps.prims, ps.contribs,
                                           nb, V_l, 1e-12);
        for (std::size_t e = 0; e < V_manual.size(); ++e)
            V_manual[e] += Vl[e];
    }
    const auto V = multigrid_integrate_veff(mg, ps, nb, V_r, 1e-12);
    ASSERT_EQ(V.size(), V_manual.size());
    for (std::size_t e = 0; e < V.size(); ++e)
        EXPECT_NEAR(V[e], V_manual[e], 1e-14 * (std::abs(V_manual[e]) + 1.0));
}

// Multi-level integrate is the exact adjoint of multi-level collocate (MAIN
// path variational property across spectral prolong/restrict).
TEST(Multigrid, MultigridIntegrateVeffIsAdjointOfMultigridCollocateRho)
{
    const CellsToyCase t;
    const auto& mg = t.mg;
    const auto& ps = t.ps;
    const int nb = t.nb;
    const std::vector<double> P = symmetric_rand(nb, 9u);
    const auto V_r = cells_rand(static_cast<std::size_t>(mg.levels[0].npts()), 23u);

    const auto rho = multigrid_collocate_rho(mg, ps, nb, P, 1e-12);
    const auto Vks = multigrid_integrate_veff(mg, ps, nb, V_r, 1e-12);

    double lhs = 0.0; // <V, ρ>_fine
    for (std::size_t g = 0; g < rho.size(); ++g)
        lhs += mg.levels[0].weight() * V_r[g] * rho[g];
    double rhs = 0.0; // <P, Vks>_F
    for (std::size_t e = 0; e < P.size(); ++e)
        rhs += P[e] * Vks[e];
    EXPECT_NEAR(lhs, rhs, 1e-9 * (std::abs(lhs) + 1.0)) << "MAIN multigrid integrate is not the adjoint of collocate";
}

// Cells path with uniform D-stack must match Γ path (fine-grid total).
TEST(Multigrid, MultigridCollocateRhoCellsWithUniformStackMatchesGamma)
{
    const CellsToyCase t;
    const auto& mg = t.mg;
    const auto& ps = t.ps;
    const int nb = t.nb;
    const std::vector<double> P = symmetric_rand(nb, 9u);
    const auto rho = multigrid_collocate_rho(mg, ps, nb, P, 1e-12);
    const std::vector<std::vector<double>> D(ps.cells.size(), P);
    const auto rho_c = multigrid_collocate_rho_cells(mg, ps, nb, D, 1e-12);
    ASSERT_EQ(rho_c.size(), rho.size());
    for (std::size_t g = 0; g < rho.size(); ++g)
        EXPECT_NEAR(rho_c[g], rho[g], 1e-12 * (std::abs(rho[g]) + 1.0));
}

// The cell-summed multi-level integration must match the Γ path.
TEST(Multigrid, MultigridIntegrateVeffCellsSummedOverCellsMatchesGamma)
{
    const CellsToyCase t;
    const auto& mg = t.mg;
    const auto& ps = t.ps;
    const int nb = t.nb;
    const auto V_r = cells_rand(static_cast<std::size_t>(mg.levels[0].npts()), 23u);
    const auto Vks = multigrid_integrate_veff(mg, ps, nb, V_r, 1e-12);
    const auto Vt = multigrid_integrate_veff_cells(mg, ps, nb, V_r, 1e-12);
    for (std::size_t e = 0; e < Vks.size(); ++e)
    {
        double s = 0.0;
        for (const auto& Vc : Vt)
            s += Vc[e];
        EXPECT_NEAR(s, Vks[e], 1e-12 * (std::abs(Vks[e]) + 1.0));
    }
}

// ── Thread reproducibility of the product path ──────────────────────────────
// The product LIST order is itself a reduction order, and both the density
// scatter and the KS integration reduce over it.

TEST(Multigrid, CollocateProductsIsThreadIndependent)
{
    const double L[3] = {10.0, 10.0, 10.0};
    const MultiGrid mg = make_multigrid(L, /*cutoff_ry*/ 60.0, /*ngrids*/ 2);
    const std::vector<GridBasisFunction> basis = thr::lattice_basis();
    const int nb = static_cast<int>(basis.size());
    const std::vector<double> P = thr::pseudo_density(nb);

    const ProductSet ref_ps = build_products(mg, basis, L, /*rel_cutoff*/ 20.0, /*eps*/ 1e-10,
                                             /*periodic*/ true);
    ASSERT_FALSE(ref_ps.by_level[0].empty());
    const std::vector<double> ref_rho = collocate_products(mg.levels[0], ref_ps.by_level[0], ref_ps.tasks_by_level[0],
                                                           ref_ps.prims, ref_ps.contribs, nb, P, 1e-10);

    for (int w : thr::kWidths)
    {
        thr::set_width(w);
        const ProductSet ps = build_products(mg, basis, L, 20.0, 1e-10, /*periodic*/ true);
        ASSERT_EQ(ps.by_level[0].size(), ref_ps.by_level[0].size()) << "thread count " << w;
        EXPECT_EQ(
            collocate_products(mg.levels[0], ps.by_level[0], ps.tasks_by_level[0], ps.prims, ps.contribs, nb, P, 1e-10),
            ref_rho)
            << "thread count " << w;
    }
    thr::set_width(1);
}

TEST(Multigrid, IntegrateProductsCellsAccumulatesIndependentlyOfThreadCount)
{
    thr::WidthRestorer restore;
    const double cell[3] = {6, 6, 6};
    const auto mg = make_multigrid(cell, 60, 2);
    const auto basis = cells_toy_basis(cell[0]);
    const int nb = static_cast<int>(basis.size());
    const auto ps = build_products(mg, basis, cell, 12, 1e-12, true, true);
    ASSERT_GT(ps.cells.size(), 1u);
    const auto field = thr::pseudo_field(mg.levels.front());
    const auto integrate = [&](int width, double initial) {
        thr::set_width(width);
        std::vector<std::vector<double>> result(ps.cells.size(),
                                                std::vector<double>(basis.size() * basis.size(), initial));
        integrate_products_cells(mg.levels.front(), ps.by_level.front(), ps.tasks_by_level.front(), ps.prims,
                                 ps.contribs, nb, field, result, 1e-12);
        return result;
    };
    const auto one = integrate(1, 0.0);
    const auto shifted = integrate(1, 0.25);
    for (std::size_t c = 0; c < one.size(); ++c)
    {
        for (std::size_t i = 0; i < one[c].size(); ++i)
            EXPECT_NEAR(shifted[c][i], 0.25 + one[c][i], 1e-12);
    }
    for (int width : thr::kWidths)
        EXPECT_EQ(integrate(width, 0.25), shifted);
}

TEST(Multigrid, IntegrateProductsIsThreadIndependent)
{
    const double L[3] = {10.0, 10.0, 10.0};
    const MultiGrid mg = make_multigrid(L, /*cutoff_ry*/ 60.0, /*ngrids*/ 2);
    const std::vector<GridBasisFunction> basis = thr::lattice_basis();
    const int nb = static_cast<int>(basis.size());
    const std::vector<double> V_l = thr::pseudo_field(mg.levels[0]);

    const ProductSet ref_ps = build_products(mg, basis, L, /*rel_cutoff*/ 20.0, /*eps*/ 1e-10,
                                             /*periodic*/ true);
    ASSERT_FALSE(ref_ps.by_level[0].empty());
    const std::vector<double> ref_ks = integrate_products(mg.levels[0], ref_ps.by_level[0], ref_ps.tasks_by_level[0],
                                                          ref_ps.prims, ref_ps.contribs, nb, V_l, 1e-10);

    for (int w : thr::kWidths)
    {
        thr::set_width(w);
        const ProductSet ps = build_products(mg, basis, L, 20.0, 1e-10, /*periodic*/ true);
        ASSERT_EQ(ps.by_level[0].size(), ref_ps.by_level[0].size()) << "thread count " << w;
        EXPECT_EQ(integrate_products(mg.levels[0], ps.by_level[0], ps.tasks_by_level[0], ps.prims, ps.contribs, nb, V_l,
                                     1e-10),
                  ref_ks)
            << "thread count " << w;
    }
    thr::set_width(1);
}

TEST(Multigrid, MultigridIntegrateVeffCellsIsThreadIndependent)
{
    const double cell[3] = {6.0, 6.0, 6.0};
    const auto mg = make_multigrid(cell, 60.0, 2, 5.0);
    const auto basis = cells_toy_basis(cell[0]);
    const int nb = static_cast<int>(basis.size());
    const auto field = thr::pseudo_field(mg.levels.front());
    for (bool screened : {false, true})
    {
        const auto ps = build_products(mg, basis, cell, 12.0, 1e-12, true, screened);
        ASSERT_GT(ps.cells.size(), 1u);
        const auto serial = multigrid_integrate_veff_cells(mg, ps, nb, field, 1e-12);
        for (int width : thr::kWidths)
        {
            thr::set_width(width);
            EXPECT_EQ(multigrid_integrate_veff_cells(mg, ps, nb, field, 1e-12), serial) << "thread count " << width;
        }
        thr::set_width(1);
    }
}
