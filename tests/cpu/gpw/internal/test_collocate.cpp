/// @file tests/cpu/gpw/internal/test_collocate.cpp
/// @brief Unit tests of cpu/gpw/internal/collocate.h: uniform-grid sizing,
///        basis-function radii, the compact basis grid, and the
///        collocation / integration round trips.
///
/// Validates the two GPW bridge identities without FFT or SCF:
///   (1) integrate_potential(V≡1) == overlap matrix S (analytic, s-Gaussians),
///   (2) ∫ ρ(r) dr == Tr(P S) for a collocated density.
/// s-type Gaussians give a closed-form overlap; the midpoint rule on a uniform
/// grid converges super-algebraically because the Gaussians decay to ~0 well
/// inside the box, so a tight tolerance is appropriate.
///
/// The `...IsThreadIndependent` tests assert bitwise equality across OpenMP
/// widths; see thread_width_helpers.h for why `==` on doubles is deliberate.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/xc_grid.h"

#include "cpu/gpw/internal/thread_width_helpers.h"

using ATV::cpu::gpw::build_compact_basis_grid;
using ATV::cpu::gpw::collocate_density;
using ATV::cpu::gpw::CompactBasisGrid;
using ATV::cpu::gpw::GridBasisFunction;
using ATV::cpu::gpw::GridPrimitive;
using ATV::cpu::gpw::integrate_potential;
using ATV::cpu::gpw::make_uniform_grid;
using ATV::cpu::gpw::UniformGrid;

namespace thr = atv_test::gpw;

namespace {

// Closed-form overlap of two s-type primitive Gaussians.
double s_overlap(double a, const double A[3], double b, const double B[3]) {
    const double p = a + b;
    double d2 = 0.0;
    for (int k = 0; k < 3; ++k)
        d2 += (A[k] - B[k]) * (A[k] - B[k]);
    return std::pow(M_PI / p, 1.5) * std::exp(-a * b / p * d2);
}

GridBasisFunction s_function(double alpha, const double c[3]) {
    GridPrimitive p;
    p.alpha = alpha;
    p.center[0] = c[0];
    p.center[1] = c[1];
    p.center[2] = c[2];
    p.l[0] = p.l[1] = p.l[2] = 0;
    p.coeff = 1.0;
    return {p};
}

} // namespace

TEST(Collocate, IntegratePotentialOfUnitPotentialRecoversOverlap) {
    const double cell[3] = {12.0, 12.0, 12.0};
    UniformGrid grid = make_uniform_grid(cell, 400.0);

    const double cA[3] = {5.0, 6.0, 6.0};
    const double cB[3] = {7.0, 6.0, 6.0};
    const double aA = 0.8, aB = 1.2;
    std::vector<GridBasisFunction> basis = {s_function(aA, cA),
                                            s_function(aB, cB)};

    std::vector<double> V1(static_cast<std::size_t>(grid.npts()), 1.0);
    std::vector<double> S = integrate_potential(grid, basis, V1);

    const double S00 = s_overlap(aA, cA, aA, cA);
    const double S01 = s_overlap(aA, cA, aB, cB);
    const double S11 = s_overlap(aB, cB, aB, cB);

    EXPECT_NEAR(S[0], S00, 1e-4 * S00);
    EXPECT_NEAR(S[1], S01, 1e-4 * std::max(1e-3, S01));
    EXPECT_NEAR(S[2], S01, 1e-4 * std::max(1e-3, S01)); // symmetry
    EXPECT_NEAR(S[3], S11, 1e-4 * S11);
}

// The KS XC block V_uv = integral phi_u Vxc phi_v of a real collocated
// density's PADE potential: symmetric and finite.
TEST(Collocate, IntegratePotentialOfXcPotentialIsSymmetricAndFinite) {
    const double cell[3] = {12.0, 12.0, 12.0};
    UniformGrid grid = make_uniform_grid(cell, 300.0);

    const double cA[3] = {5.5, 6.0, 6.0};
    const double cB[3] = {6.5, 6.0, 6.0};
    std::vector<GridBasisFunction> basis = {s_function(0.9, cA),
                                            s_function(1.1, cB)};
    std::vector<double> P = {1.0, 0.2, 0.2, 0.8};

    std::vector<double> rho = collocate_density(grid, basis, P);
    const ATV::cpu::gpw::XcOnGrid xc = ATV::cpu::gpw::xc_grid_pade(grid, rho);

    std::vector<double> Vxc = integrate_potential(grid, basis, xc.vxc_r);
    ASSERT_EQ(Vxc.size(), 4u);
    EXPECT_NEAR(Vxc[1], Vxc[2], 1e-12 * std::max(1.0, std::abs(Vxc[1])));
    for (double v : Vxc)
        EXPECT_TRUE(std::isfinite(v));
}

TEST(Collocate, CollocateDensityIntegratesToTracePS) {
    const double cell[3] = {12.0, 12.0, 12.0};
    UniformGrid grid = make_uniform_grid(cell, 400.0);

    const double cA[3] = {5.0, 6.0, 6.0};
    const double cB[3] = {7.0, 6.0, 6.0};
    const double aA = 0.8, aB = 1.2;
    std::vector<GridBasisFunction> basis = {s_function(aA, cA),
                                            s_function(aB, cB)};

    // Symmetric density matrix.
    std::vector<double> P = {1.0, 0.3, 0.3, 0.7};

    std::vector<double> rho = collocate_density(grid, basis, P);
    double integral = 0.0;
    for (double v : rho)
        integral += v;
    integral *= grid.weight();

    const double S00 = s_overlap(aA, cA, aA, cA);
    const double S01 = s_overlap(aA, cA, aB, cB);
    const double S11 = s_overlap(aB, cB, aB, cB);
    // Tr(P S) with symmetric P, S: P00 S00 + 2 P01 S01 + P11 S11.
    const double trace_ps = P[0] * S00 + 2.0 * P[1] * S01 + P[3] * S11;

    EXPECT_NEAR(integral, trace_ps, 1e-4 * std::abs(trace_ps));
}

TEST(Collocate, MakeUniformGridRoundsCutoffUpToFftLength) {
    const double cell[3] = {10.0, 10.0, 10.0};
    UniformGrid g = make_uniform_grid(cell, 400.0);
    // The cutoff requires 63 points. The next FFTSG length is 64.
    for (int n : g.n)
        EXPECT_EQ(n, 64);
    EXPECT_GT(g.weight(), 0.0);
}

TEST(Collocate, MakeUniformGridRejectsUnsupportedLengthsAndCutoffs) {
    const double cell[3] = {8, 8, 8};
    EXPECT_THROW(
        make_uniform_grid(cell, std::numeric_limits<double>::quiet_NaN()),
        std::invalid_argument);
    EXPECT_THROW(make_uniform_grid(cell, 0), std::invalid_argument);
    const double large[3] = {8, 8, 4096};
    EXPECT_THROW(make_uniform_grid(large, 1), std::invalid_argument);
}

// ── Center-derivative reach ────────────────────────────────────────────────
// d φ / dR_k = 2α φ_{l_k+1} − l_k φ_{l_k−1}: the l+1 component decays as
// r^{l+1} e^{−αr²} against φ's r^l e^{−αr²}, so it crosses any fixed eps
// FARTHER out than φ does. Every consumer that sizes lattice-image ranges for
// a loop whose pair reach is `radius(dφ_μ) + radius(φ_ν)` must therefore size
// them from the derivative radius, not from φ's — sizing from 2·max radius(φ)
// silently drops images from the gradient that the energy's own lattice sum
// keeps. This pins the inequality that rule rests on.
TEST(Collocate, BasisFunctionRadiusOfCenterDerivativeExceedsFunctionRadius) {
    for (double alpha : {0.15, 0.5, 2.0, 8.0}) {
        GridBasisFunction s;
        s.push_back(GridPrimitive{alpha, {0.0, 0.0, 0.0}, {0, 0, 0}, 1.0});

        // d/dR_x of an s primitive is the 2α·p_x component alone.
        GridBasisFunction dsx;
        dsx.push_back(
            GridPrimitive{alpha, {0.0, 0.0, 0.0}, {1, 0, 0}, 2.0 * alpha});

        for (double eps : {1e-6, 1e-8, 1e-10, 1e-12}) {
            const double r = ATV::cpu::gpw::basis_function_radius(s, eps);
            const double rd = ATV::cpu::gpw::basis_function_radius(dsx, eps);
            EXPECT_GT(rd, r) << "alpha=" << alpha << " eps=" << eps
                             << " radius(phi)=" << r << " radius(dphi)=" << rd;
        }
    }
}

TEST(Collocate, BuildCompactBasisGridSkipsEmptyRowsAndKeepsBasisIndices) {
    UniformGrid grid;
    grid.n[0] = 5;
    grid.n[1] = grid.n[2] = 1;
    grid.L[0] = 5;
    grid.L[1] = grid.L[2] = 1;
    const std::vector<GridBasisFunction> basis{{{30, {3, 0, 0}, {0, 0, 0}, 2}},
                                               {{30, {8, 0, 0}, {0, 0, 0}, 1}},
                                               {{30, {1, 0, 0}, {0, 0, 0}, -3}},
                                               {{30, {3, 0, 0}, {0, 0, 0}, 4}}};
    const auto compact = build_compact_basis_grid(grid, basis, false, 1e-10);
    EXPECT_EQ(compact.gidx, (std::vector<long>{1, 3}));
    EXPECT_EQ(compact.off, (std::vector<std::size_t>{0, 1, 3}));
    EXPECT_EQ(compact.fu, (std::vector<int>{2, 0, 3}));
    EXPECT_EQ(compact.fv, (std::vector<double>{-3, 2, 4}));
}

TEST(Collocate,
     BuildCompactBasisGridContractsMixedCartesianPowersBeforeScreening) {
    UniformGrid grid;
    for (int d = 0; d < 3; ++d) {
        grid.n[d] = 2;
        grid.L[d] = 2;
    }
    const GridBasisFunction basis{{.5, {0, 0, 0}, {1, 1, 2}, 2},
                                  {1, {0, 0, 0}, {2, 1, 1}, -1}};
    const auto compact = build_compact_basis_grid(grid, {basis}, false, 1e-10);
    ASSERT_EQ(compact.gidx, (std::vector<long>{7}));
    ASSERT_EQ(compact.fv.size(), 1u);
    EXPECT_NEAR(compact.fv[0], 2 * std::exp(-1.5) - std::exp(-3.), 1e-15);
}

TEST(Collocate, BuildCompactBasisGridInBatchesPreservesPeriodizedValues) {
    // The derivative windows exceed the box and centers are unwrapped.
    // Grouping functions in batches must preserve every image sum and the
    // eps screening used in the full derivative CBG.
    const double cell[3] = {4.0, 4.0, 4.0};
    const auto grid = make_uniform_grid(cell, 24.0);
    std::vector<GridBasisFunction> derivatives;
    for (double center : {-0.3, 4.7})
        for (int axis = 0; axis < 3; ++axis) {
            GridPrimitive p{0.3, {center, 1.1, 2.2}, {0, 0, 0}, 0.6};
            p.l[axis] = 1; // center derivative of exp(-0.3 |r-R|^2)
            derivatives.push_back({p});
        }
    constexpr double eps = 1e-10;
    const auto full = build_compact_basis_grid(grid, derivatives, true, eps);
    std::vector<double> values(derivatives.size() * grid.npts(), 0.0);
    for (std::size_t a = 0; a < full.gidx.size(); ++a)
        for (std::size_t i = full.off[a]; i < full.off[a + 1]; ++i)
            values[full.fu[i] * grid.npts() + full.gidx[a]] = full.fv[i];
    for (int u = 0; u < 2; ++u) {
        const std::vector<GridBasisFunction> batch{
            derivatives[3 * u], derivatives[3 * u + 1], derivatives[3 * u + 2]};
        const auto streamed = build_compact_basis_grid(grid, batch, true, eps);
        std::vector<double> actual(3 * grid.npts(), 0.0);
        for (std::size_t a = 0; a < streamed.gidx.size(); ++a)
            for (std::size_t i = streamed.off[a]; i < streamed.off[a + 1]; ++i)
                actual[streamed.fu[i] * grid.npts() + streamed.gidx[a]] =
                    streamed.fv[i];
        for (int axis = 0; axis < 3; ++axis)
            for (long g = 0; g < grid.npts(); ++g)
                EXPECT_DOUBLE_EQ(actual[axis * grid.npts() + g],
                                 values[(3 * u + axis) * grid.npts() + g]);
    }
}

// The CSR LAYOUT of the compact basis grid must not depend on the thread
// count. The layout fixes the summation order of every density and KS
// contraction built on it, so a thread-dependent layout is a thread-dependent
// Hamiltonian even when every kernel reading it is itself deterministic.
TEST(Collocate, BuildCompactBasisGridLayoutIsThreadIndependent) {
    const UniformGrid grid = thr::cube_grid(32);
    const std::vector<GridBasisFunction> basis = thr::lattice_basis();

    const CompactBasisGrid ref =
        build_compact_basis_grid(grid, basis, /*periodic*/ true);
    ASSERT_FALSE(ref.fu.empty());

    for (int w : thr::kWidths) {
        thr::set_width(w);
        const CompactBasisGrid got =
            build_compact_basis_grid(grid, basis, /*periodic*/ true);
        ASSERT_EQ(got.gidx, ref.gidx) << "thread count " << w;
        ASSERT_EQ(got.off, ref.off) << "thread count " << w;
        ASSERT_EQ(got.fu, ref.fu) << "thread count " << w;
        ASSERT_EQ(got.fv, ref.fv) << "thread count " << w;
    }
    thr::set_width(1);
}

// ρ(r) from the compact grid.
TEST(Collocate, CollocateDensityIsThreadIndependent) {
    const UniformGrid grid = thr::cube_grid(32);
    const std::vector<GridBasisFunction> basis = thr::lattice_basis();
    const int nb = static_cast<int>(basis.size());
    const std::vector<double> P = thr::pseudo_density(nb);

    const CompactBasisGrid cbg =
        build_compact_basis_grid(grid, basis, /*periodic*/ true);
    const std::vector<double> ref = collocate_density(cbg, nb, P);

    for (int w : thr::kWidths) {
        thr::set_width(w);
        EXPECT_EQ(collocate_density(cbg, nb, P), ref) << "thread count " << w;
    }
    thr::set_width(1);
}

// The KS grid block: the reduction that carried the OT defect.
TEST(Collocate, IntegratePotentialIsThreadIndependent) {
    const UniformGrid grid = thr::cube_grid(32);
    const std::vector<GridBasisFunction> basis = thr::lattice_basis();
    const int nb = static_cast<int>(basis.size());
    const std::vector<double> V_r = thr::pseudo_field(grid);

    const CompactBasisGrid cbg =
        build_compact_basis_grid(grid, basis, /*periodic*/ true);
    const std::vector<double> ref = integrate_potential(cbg, nb, V_r);

    for (int w : thr::kWidths) {
        thr::set_width(w);
        EXPECT_EQ(integrate_potential(cbg, nb, V_r), ref)
            << "thread count " << w;
    }
    // Same width twice: catches a split that follows the schedule, not the count.
    thr::set_width(16);
    for (int rep = 0; rep < 4; ++rep)
        EXPECT_EQ(integrate_potential(cbg, nb, V_r), ref) << "repeat " << rep;
    thr::set_width(1);
}

TEST(Collocate, PeriodicBasisPanelsPreserveDensityAndAdjointOnPartialTiles) {
    const UniformGrid grid{{7, 5, 11}, {6, 4, 8}};
    const std::vector<GridBasisFunction> basis{
        {{0.4, {-1, 2, 3}, {1, 0, 0}, 0.8}, {0.7, {-1, 2, 3}, {1, 0, 0}, -0.3}},
        {{6, {5, 1, 7}, {0, 1, 1}, 1}},
        {{4, {2, 0, 1}, {0, 0, 0}, 1}}};
    const std::vector<double> P{1, 0.2, -0.4, 0.2, 0.8, 0.3, -0.4, 0.3, 1.2};
    const auto csr = build_compact_basis_grid(grid, basis, true, 1e-10);
    const auto panels =
        ATV::cpu::gpw::internal::periodic_basis_panels(grid, basis, 1e-10);
    const auto ref = collocate_density(csr, 3, P);
    const auto rho = collocate_density(panels, 3, P);
    for (long i = 0; i < grid.npts(); ++i)
        EXPECT_NEAR(rho[i], ref[i], 1e-13);
    const auto V = integrate_potential(panels, 3, ref);
    const auto expected = integrate_potential(csr, 3, ref);
    for (int i = 0; i < 9; ++i)
        EXPECT_NEAR(V[i], expected[i], 1e-13);
}

TEST(Collocate, CollocateDensitySumsBothTrianglesAcrossColumnBlocks) {
    constexpr int n = 49; // First column beyond the 48-column block.
    CompactBasisGrid grid;
    grid.npts = 1;
    grid.tiles.push_back({{0}, std::vector<int>(n), std::vector<double>(n, 1)});
    auto& functions = grid.tiles.front().functions;
    std::iota(functions.begin(), functions.end(), 0);
    std::vector<double> P(n * n);
    P[48] = 2;
    P[48 * n] = 3;
    EXPECT_EQ(collocate_density(grid, n, P), std::vector<double>{5});
}

TEST(Collocate, IntegratePotentialMatchesSignedGridAcrossColumnBlocks) {
    const UniformGrid grid{{3, 3, 5}, {6, 6, 10}};
    constexpr int n = 103;
    std::vector<GridBasisFunction> basis;
    for (int j = 0; j < n; ++j)
        basis.push_back({{1.0 + 0.01 * j, {2, 2, 4}, {0, 0, 0}, 1}});
    std::vector<double> potential(grid.npts());
    for (long i = 0; i < grid.npts(); ++i)
        potential[i] = (i % 5) - 1.5;
    const auto csr = build_compact_basis_grid(grid, basis, true, 1e-10);
    const auto panels =
        ATV::cpu::gpw::internal::periodic_basis_panels(grid, basis, 1e-10);
    const auto expected = integrate_potential(csr, n, potential);
    const auto actual = integrate_potential(panels, n, potential);
    for (int i = 0; i < n * n; ++i)
        EXPECT_NEAR(actual[i], expected[i], 1e-13);
}

TEST(Collocate, IntegratePotentialOwnsSparseRowsAcrossBands) {
    CompactBasisGrid grid;
    grid.weight = 0.5;
    grid.tiles.push_back({{0}, {1, 255, 256, 511}, {1, 2, 3, 4}});
    grid.tiles.push_back({{1}, {1, 511}, {2, 1}});
    const auto v = integrate_potential(grid, 512, {2, -4});
    EXPECT_DOUBLE_EQ(v[512 + 511], 0);
    EXPECT_DOUBLE_EQ(v[255 * 512 + 256], 6);
    EXPECT_DOUBLE_EQ(v[511 * 512 + 256], 12);
    EXPECT_DOUBLE_EQ(v[511 * 512 + 511], 14);
}

TEST(Collocate, PanelForcesRetainDerivativeOutsideScreenedOrbital) {
    // At x=4, exp(-16) is screened but 8 exp(-16) survives.
    const UniformGrid grid{{16, 1, 1}, {16, 16, 16}};
    const std::vector<GridBasisFunction> basis{{{1, {0, 0, 0}, {0, 0, 0}, 1}},
                                               {{1, {4, 0, 0}, {0, 0, 0}, 1}}};
    constexpr double eps = 5e-7;
    const auto panels =
        ATV::cpu::gpw::internal::periodic_basis_panels(grid, basis, eps);
    std::vector<std::array<GridBasisFunction, 3>> derivatives(2);
    for (int u = 0; u < 2; ++u)
        for (int d = 0; d < 3; ++d) {
            auto p = basis[u][0];
            p.l[d] = 1;
            p.coeff = 2;
            derivatives[u][d] = {p};
        }
    std::vector<double> potential(grid.npts());
    potential[4] = 1;
    const auto forces = ATV::cpu::gpw::internal::panel_forces(
        grid, panels, derivatives, {1, 0.5, 0.5, 1}, potential, eps);
    EXPECT_NEAR(forces[0][0], -8 * grid.weight() * std::exp(-16.), 1e-15);
    EXPECT_DOUBLE_EQ(forces[0][1], 0.);
    EXPECT_DOUBLE_EQ(forces[0][2], 0.);
}
