/// @file tests/cpu/gpw/test_cpu_gpw_collocate.cpp
/// @brief GPW D2: uniform-grid collocation / integration round trips.
///
/// Validates the two GPW bridge identities without FFT or SCF:
///   (1) integrate_potential(V≡1) == overlap matrix S (analytic, s-Gaussians),
///   (2) ∫ ρ(r) dr == Tr(P S) for a collocated density.
/// s-type Gaussians give a closed-form overlap; the midpoint rule on a uniform
/// grid converges super-algebraically because the Gaussians decay to ~0 well
/// inside the box, so a tight tolerance is appropriate.

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/collocate.h"

using ATV::cpu::gpw::collocate_density;
using ATV::cpu::gpw::GridBasisFunction;
using ATV::cpu::gpw::GridPrimitive;
using ATV::cpu::gpw::integrate_potential;
using ATV::cpu::gpw::make_uniform_grid;
using ATV::cpu::gpw::UniformGrid;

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

TEST(GpwCollocate, IntegratePotentialOneRecoversOverlap) {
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

TEST(GpwCollocate, DensityIntegratesToTracePS) {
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

TEST(GpwCollocate, GridSizingFromCutoff) {
    const double cell[3] = {10.0, 10.0, 10.0};
    UniformGrid g = make_uniform_grid(cell, 400.0);
    // The cutoff requires 63 points. The next FFTSG length is 64.
    for (int n : g.n)
        EXPECT_EQ(n, 64);
    EXPECT_GT(g.weight(), 0.0);
}

TEST(GpwCollocate, GridSizingRejectsUnsupportedLengthsAndCutoffs) {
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
TEST(GpwCollocate, CenterDerivativeReachesFartherThanTheFunction) {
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

TEST(GpwCollocate, StreamedDerivativesPreservePeriodizedValues) {
    using ATV::cpu::gpw::build_compact_basis_grid;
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
