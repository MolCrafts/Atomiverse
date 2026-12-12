/// @file tests/cpu/gpw/internal/test_xc_grid.cpp
/// @brief Unit tests of cpu/gpw/internal/xc_grid.h: the PADE XC energy and
///        potential on the grid (`xc_grid_pade`, `xc_grid_pade_lsd`).
///
/// The `...IsThreadIndependent` tests assert bitwise equality across OpenMP
/// widths; see thread_width_helpers.h for why `==` on doubles is deliberate.

#include <algorithm>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/xc_grid.h"
#include "atomiverse/cpu/xc/xc_functional.h"

#include "cpu/gpw/internal/thread_width_helpers.h"

using ATV::cpu::gpw::collocate_density;
using ATV::cpu::gpw::GridBasisFunction;
using ATV::cpu::gpw::GridPrimitive;
using ATV::cpu::gpw::make_uniform_grid;
using ATV::cpu::gpw::UniformGrid;
using ATV::cpu::gpw::xc_grid_pade;
using ATV::cpu::gpw::XcOnGrid;

namespace thr = atv_test::gpw;

namespace {
GridBasisFunction s_function(double alpha, const double c[3]) {
    GridPrimitive p;
    p.alpha = alpha;
    p.center[0] = c[0];
    p.center[1] = c[1];
    p.center[2] = c[2];
    p.coeff = 1.0;
    return {p};
}
} // namespace

// Constant density over the box: E_xc = Volume * rho0 * exc(rho0/2, rho0/2),
// and the grid potential equals the pointwise PADE potential everywhere.
TEST(XcGrid, XcGridPadeMatchesPointwiseFunctionalOnConstantDensity) {
    const double cell[3] = {8.0, 8.0, 8.0};
    UniformGrid grid = make_uniform_grid(cell, 200.0);

    const double rho0 = 0.15;
    std::vector<double> rho_r(static_cast<std::size_t>(grid.npts()), rho0);

    XcOnGrid xc = xc_grid_pade(grid, rho_r);

    const ATV::cpu::xc::XCOutput ref = ATV::cpu::xc::evaluate_xc(
        ATV::cpu::xc::XCType::PADE, 0.5 * rho0, 0.5 * rho0);
    const double volume = cell[0] * cell[1] * cell[2];
    const double e_expected = volume * ref.energy_density;

    EXPECT_NEAR(xc.e_xc, e_expected, 1e-10 * std::abs(e_expected));
    ASSERT_EQ(static_cast<long>(xc.vxc_r.size()), grid.npts());
    EXPECT_DOUBLE_EQ(xc.vxc_r[0], ref.vrho_alpha);
    EXPECT_DOUBLE_EQ(xc.vxc_r[grid.npts() / 2], ref.vrho_alpha);
}

// From a real collocated density: energy equals the explicit weighted sum.
TEST(XcGrid, XcGridPadeEnergyMatchesWeightedSumOnCollocatedDensity) {
    const double cell[3] = {12.0, 12.0, 12.0};
    UniformGrid grid = make_uniform_grid(cell, 300.0);

    const double cA[3] = {5.5, 6.0, 6.0};
    const double cB[3] = {6.5, 6.0, 6.0};
    std::vector<GridBasisFunction> basis = {s_function(0.9, cA),
                                            s_function(1.1, cB)};
    std::vector<double> P = {1.0, 0.2, 0.2, 0.8};

    std::vector<double> rho = collocate_density(grid, basis, P);
    XcOnGrid xc = xc_grid_pade(grid, rho);

    // Independent recomputation of the energy from the same density.
    double e_manual = 0.0;
    const double w = grid.weight();
    for (double r : rho) {
        if (r > 1e-12)
            e_manual += w
                        * ATV::cpu::xc::evaluate_xc(ATV::cpu::xc::XCType::PADE,
                                                    0.5 * r, 0.5 * r)
                              .energy_density;
    }
    EXPECT_NEAR(xc.e_xc, e_manual, 1e-12 * std::max(1.0, std::abs(e_manual)));
    EXPECT_LT(xc.e_xc, 0.0); // XC energy is negative for a real density
}

// E_xc: an OpenMP `reduction(+ : e)` merges its partials in thread-completion
// order, so this differed run to run even at one fixed width.
TEST(XcGrid, XcGridPadeEnergyIsThreadIndependent) {
    if (!thr::set_width(1))
        GTEST_SKIP() << "no OpenMP in this build";
    const UniformGrid grid = thr::cube_grid(48);
    const long ng = grid.npts();
    std::vector<double> rho(static_cast<std::size_t>(ng));
    for (long i = 0; i < ng; ++i)
        rho[static_cast<std::size_t>(i)] =
            0.3 + 0.29 * std::sin(0.0007 * static_cast<double>(i));

    const double ref = xc_grid_pade(grid, rho).e_xc;
    ASSERT_NE(ref, 0.0);

    for (int w : thr::kWidths) {
        thr::set_width(w);
        EXPECT_EQ(xc_grid_pade(grid, rho).e_xc, ref) << "thread count " << w;
    }
    thr::set_width(16);
    for (int rep = 0; rep < 4; ++rep)
        EXPECT_EQ(xc_grid_pade(grid, rho).e_xc, ref) << "repeat " << rep;
    thr::set_width(1);
}

// Spin-resolved E_xc (UKS / PADE LSD): same ChunkedRange reduction as the
// closed-shell path; this gate closes the dual-density gap that reg_cpmd-uks
// hit under threading (~3e-5) before 0f78ff6d. XcOnGridSpin exposes only e_xc
// (no separate e_x / e_c), so the energy compare is on that single double.
TEST(XcGrid, XcGridPadeLsdEnergyIsThreadIndependent) {
    if (!thr::set_width(1))
        GTEST_SKIP() << "no OpenMP in this build";
    const UniformGrid grid = thr::cube_grid(48);
    const long ng = grid.npts();
    // Unequal spin channels so the path is not a collapse of xc_grid_pade.
    std::vector<double> rho_a(static_cast<std::size_t>(ng));
    std::vector<double> rho_b(static_cast<std::size_t>(ng));
    for (long i = 0; i < ng; ++i) {
        const double t = static_cast<double>(i);
        rho_a[static_cast<std::size_t>(i)] = 0.22 + 0.18 * std::sin(0.0007 * t);
        rho_b[static_cast<std::size_t>(i)] = 0.11 + 0.09 * std::cos(0.0011 * t);
    }

    const double ref = ATV::cpu::gpw::xc_grid_pade_lsd(grid, rho_a, rho_b).e_xc;
    ASSERT_NE(ref, 0.0);

    for (int w : thr::kWidths) {
        thr::set_width(w);
        EXPECT_EQ(ATV::cpu::gpw::xc_grid_pade_lsd(grid, rho_a, rho_b).e_xc, ref)
            << "thread count " << w;
    }
    thr::set_width(16);
    for (int rep = 0; rep < 4; ++rep)
        EXPECT_EQ(ATV::cpu::gpw::xc_grid_pade_lsd(grid, rho_a, rho_b).e_xc, ref)
            << "repeat " << rep;
    thr::set_width(1);
}
