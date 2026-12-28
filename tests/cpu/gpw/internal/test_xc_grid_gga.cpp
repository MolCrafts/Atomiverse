/// @file tests/cpu/gpw/internal/test_xc_grid_gga.cpp
/// @brief Unit tests of cpu/gpw/internal/xc_grid_gga.h: the GGA XC energy and
///        potential on the grid (`xc_grid_gga` and its per-functional
///        wrappers, closed-shell and spin-resolved): the point value at constant
///        density, E_xc of a Gaussian, spin collapse, and functional-derivative
///        consistency.

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/xc_grid.h"
#include "atomiverse/cpu/gpw/internal/xc_grid_gga.h"
#include "atomiverse/cpu/xc/xc_functional.h"

using ATV::cpu::gpw::make_uniform_grid;
using ATV::cpu::gpw::UniformGrid;
using ATV::cpu::gpw::xc_grid_pbe;
using ATV::cpu::gpw::XcOnGrid;

namespace {
std::vector<double> gaussian_density(const UniformGrid& grid, const double c[3],
                                     double alpha, double amp) {
    const long ng = grid.npts();
    std::vector<double> rho(static_cast<std::size_t>(ng));
    for (long g = 0; g < ng; ++g) {
        double r[3];
        grid.point(g, r);
        const double dx = r[0] - c[0], dy = r[1] - c[1], dz = r[2] - c[2];
        rho[g] = amp * std::exp(-alpha * (dx * dx + dy * dy + dz * dz));
    }
    return rho;
}

/// One functional: its closed-shell and spin-resolved entries, and the E_xc
/// [Ha] of rho(r) = exp(-0.8 r^2) Bohr^-3, closed shell and split 0.55 / 0.45.
/// 4 pi int_0^6 r^2 f_xc dr on 400 Gauss-Legendre points, f_xc from PySCF
/// 2.15.1 dft.libxc.eval_xc with libxc 7.1.2 (OptB88VdW: gga_x_b88 with beta =
/// 0.003368671161034469, gamma = 6.981317007977318, and lda_c_pw_mod).
struct Row {
    ATV::cpu::xc::XCType type;
    XcOnGrid (*closed)(const UniformGrid&, const std::vector<double>&);
    ATV::cpu::gpw::XcOnGridSpin (*spin)(const UniformGrid&,
                                        const std::vector<double>&,
                                        const std::vector<double>&);
    double gaussian, gaussian_spin;
};

using ATV::cpu::xc::XCType;
namespace gpw = ATV::cpu::gpw;
constexpr Row kRows[] = {
    {XCType::PBE, gpw::xc_grid_pbe, gpw::xc_grid_pbe_spin, -4.2866955566138,
     -4.2935540392926},
    {XCType::PBEsol, gpw::xc_grid_pbesol, gpw::xc_grid_pbesol_spin,
     -4.2294416132839, -4.2362871545648},
    {XCType::RevPBE, gpw::xc_grid_revpbe, gpw::xc_grid_revpbe_spin,
     -4.3131796006012, -4.3199983556225},
    {XCType::RPBE, gpw::xc_grid_rpbe, gpw::xc_grid_rpbe_spin, -4.3156259768210,
     -4.3224407795256},
    {XCType::BLYP, gpw::xc_grid_blyp, gpw::xc_grid_blyp_spin, -4.2442179885646,
     -4.2513083155121},
    {XCType::OptB88VdW, gpw::xc_grid_optb88_vdw, gpw::xc_grid_optb88_vdw_spin,
     -4.4183061965953, -4.4248565261007},
};
} // namespace

// Constant density: the gradient terms vanish and only the point value is left.
TEST(XcGridGga, XcGridGgaIsPointValueOnConstantDensity) {
    const double cell[3] = {8.0, 8.0, 8.0};
    const UniformGrid grid = make_uniform_grid(cell, 150.0);
    const std::vector<double> rho(static_cast<std::size_t>(grid.npts()), 0.2);
    for (const auto& row : kRows) {
        SCOPED_TRACE(static_cast<int>(row.type));
        const XcOnGrid xc = row.closed(grid, rho);
        const auto ref = ATV::cpu::xc::evaluate_xc(row.type, 0.1, 0.1, 0, 0, 0);
        EXPECT_NEAR(xc.e_xc, 512 * ref.energy_density,
                    1e-9 * std::abs(512 * ref.energy_density));
        EXPECT_NEAR(xc.vxc_r[0], ref.vrho_alpha, 1e-9);
        EXPECT_NEAR(xc.vxc_r[grid.npts() / 2], ref.vrho_alpha, 1e-9);
    }
}

TEST(XcGridGga, XcGridGgaMatchesRadialIntegralOnGaussian) {
    const double cell[3] = {10.0, 10.0, 10.0};
    const UniformGrid grid = make_uniform_grid(cell, 200.0);
    const double c[3] = {5.0, 5.0, 5.0};
    const auto rho = gaussian_density(grid, c, 0.8, 1.0);
    auto ra = rho, rb = rho;
    for (std::size_t g = 0; g < rho.size(); ++g) {
        ra[g] *= 0.55;
        rb[g] *= 0.45;
    }
    for (const auto& row : kRows) {
        SCOPED_TRACE(static_cast<int>(row.type));
        EXPECT_NEAR(row.closed(grid, rho).e_xc, row.gaussian, 1e-6);
        EXPECT_NEAR(row.spin(grid, ra, rb).e_xc, row.gaussian_spin, 1e-6);
    }
}

TEST(XcGridGga, XcGridGgaSpinCollapsesToClosedShell) {
    const double cell[3] = {8.0, 8.0, 8.0};
    const UniformGrid grid = make_uniform_grid(cell, 120.0);
    const double c[3] = {4.0, 4.0, 4.0};
    const auto rho = gaussian_density(grid, c, 0.8, 1.0);
    auto half = rho;
    for (double& x : half)
        x *= 0.5;
    for (const auto& row : kRows) {
        SCOPED_TRACE(static_cast<int>(row.type));
        const auto closed = row.closed(grid, rho);
        const auto spin = row.spin(grid, half, half);
        EXPECT_NEAR(closed.e_xc, spin.e_xc, 1e-9 * std::abs(closed.e_xc));
        for (std::size_t g = 0; g < rho.size(); ++g) {
            EXPECT_NEAR(closed.vxc_r[g], spin.vxc_a[g], 1e-8);
            EXPECT_NEAR(spin.vxc_a[g], spin.vxc_b[g], 1e-12);
        }
    }
}

TEST(XcGridGga, XcGridPbeSpinUsesCp2kMinorityFloorAndDensityCutoff) {
    const double cell[3] = {4, 4, 4};
    const auto grid = make_uniform_grid(cell, 16);
    const auto n = static_cast<std::size_t>(grid.npts());
    constexpr double floor = 1.0e4 * std::numeric_limits<double>::epsilon();
    const auto ref = ATV::cpu::xc::evaluate_xc(ATV::cpu::xc::XCType::PBE, .2,
                                               floor, 0, 0, 0);
    for (double minority :
         {-0.25, -.01, 0.0, floor / 2, std::nextafter(floor, 0.), floor}) {
        const auto result = xc_grid_pbe_spin(grid, std::vector<double>(n, .2),
                                             std::vector<double>(n, minority));
        EXPECT_NEAR(result.e_xc, 64 * ref.energy_density, 1e-12);
        EXPECT_NEAR(result.vxc_a[0], ref.vrho_alpha, 1e-12);
        EXPECT_NEAR(result.vxc_b[0], ref.vrho_beta, 1e-12);
    }
    const auto vacuum = xc_grid_pbe_spin(grid, std::vector<double>(n, 1e-10),
                                         std::vector<double>(n, -.1));
    EXPECT_DOUBLE_EQ(vacuum.e_xc, 0);
    EXPECT_DOUBLE_EQ(vacuum.vxc_a[0], 0);
    EXPECT_DOUBLE_EQ(vacuum.vxc_b[0], 0);
    const double active = std::nextafter(1e-10, 1.);
    const auto edge = xc_grid_pbe_spin(grid, std::vector<double>(n, active),
                                       std::vector<double>(n, -.1));
    const auto point =
        ATV::cpu::xc::evaluate_xc(ATV::cpu::xc::XCType::PBE, active, floor);
    EXPECT_NEAR(edge.vxc_b[0], point.vrho_beta, 1e-12);
    EXPECT_LT(edge.vxc_b[0], 0.);
}

// Functional-derivative consistency: for a band-limited perturbation direction
// `bump`, d E_xc / d eps = integral v_xc bump dr. Central finite difference vs
// the assembled v_xc (this exercises the divergence term and its adjoint).
TEST(XcGridGga, XcGridPbePotentialIsFunctionalDerivative) {
    const double cell[3] = {8.0, 8.0, 8.0};
    UniformGrid grid = make_uniform_grid(cell, 120.0);
    const long ng = grid.npts();
    const double w = grid.weight();

    const double cR[3] = {3.5, 4.0, 4.0};
    std::vector<double> rho = gaussian_density(grid, cR, 0.7, 1.0);
    // Smooth perturbation direction (well-resolved => band-limited, no Nyquist).
    const double cB[3] = {4.5, 4.0, 4.0};
    std::vector<double> bump = gaussian_density(grid, cB, 0.9, 1.0);

    XcOnGrid xc0 = xc_grid_pbe(grid, rho);
    double analytic = 0.0; // integral v_xc * bump
    for (long g = 0; g < ng; ++g)
        analytic += w * xc0.vxc_r[g] * bump[g];

    const double eps = 1e-5;
    std::vector<double> rp(rho.size()), rm(rho.size());
    for (long g = 0; g < ng; ++g) {
        rp[g] = rho[g] + eps * bump[g];
        rm[g] = rho[g] - eps * bump[g];
    }
    const double ep =
        ATV::cpu::gpw::xc_grid_gga(grid, rp, ATV::cpu::xc::XCType::PBE,
                                   ATV::electronic::XcOrder::Energy)
            .e_xc;
    const double em =
        ATV::cpu::gpw::xc_grid_gga(grid, rm, ATV::cpu::xc::XCType::PBE,
                                   ATV::electronic::XcOrder::Energy)
            .e_xc;
    const double fd = (ep - em) / (2.0 * eps);

    EXPECT_NEAR(fd, analytic, 1e-4 * std::max(1.0, std::abs(analytic)))
        << "fd=" << fd << " analytic=" << analytic;
}

TEST(XcGridGga, XcGridGgaSpinEnergyOrderMatchesLibxcOnConstantDensity) {
    UniformGrid grid;
    for (int d = 0; d < 3; ++d) {
        grid.n[d] = 8;
        grid.L[d] = 8;
    }
    const std::vector<double> ra(static_cast<std::size_t>(grid.npts()), 0.12);
    const std::vector<double> rb(ra.size(), 0.08);
    // libxc 7.0.0 printed through PySCF 2.14.0 eval_xc('PBE', spin=1, deriv=1):
    // rho_a=.12, rho_b=.08, sigma=0 => epsilon=-.49339204305519685 Ha.
    constexpr double f_xc = -0.09867840861103938; // Ha/Bohr^3
    using ATV::cpu::gpw::xc_grid_gga_spin;
    using ATV::cpu::xc::XCType;
    using ATV::electronic::XcOrder;
    const auto energy =
        xc_grid_gga_spin(grid, ra, rb, XCType::PBE, XcOrder::Energy);
    const auto first =
        xc_grid_gga_spin(grid, ra, rb, XCType::PBE, XcOrder::First);
    EXPECT_NEAR(energy.e_xc, 512 * f_xc, 1e-11);
    EXPECT_DOUBLE_EQ(energy.e_xc, first.e_xc);
    EXPECT_TRUE(energy.vxc_a.empty());
    EXPECT_TRUE(energy.vxc_b.empty());
    EXPECT_EQ(first.vxc_a.size(), ra.size());
}

TEST(XcGridGga, XcGridGgaSpinRejectsSecondOrder) {
    UniformGrid grid;
    for (int d = 0; d < 3; ++d) {
        grid.n[d] = 8;
        grid.L[d] = 8;
    }
    const std::vector<double> ra(static_cast<std::size_t>(grid.npts()), 0.12);
    const std::vector<double> rb(ra.size(), 0.08);
    using ATV::cpu::gpw::xc_grid_gga_spin;
    using ATV::cpu::xc::XCType;
    using ATV::electronic::XcOrder;
    EXPECT_THROW(xc_grid_gga_spin(grid, ra, rb, XCType::PBE, XcOrder::Second),
                 std::invalid_argument);
}

TEST(XcGridGga, XcGridGgaSpinPotentialIsEnergyFunctionalDerivative) {
    UniformGrid grid;
    for (int d = 0; d < 3; ++d) {
        grid.n[d] = 8;
        grid.L[d] = 8;
    }
    const auto n = static_cast<std::size_t>(grid.npts());
    std::vector<double> ra(n), rb(n), ba(n), bb(n);
    for (std::size_t g = 0; g < n; ++g) {
        double r[3];
        grid.point(static_cast<long>(g), r);
        const double ca = std::cos(2 * M_PI * r[0] / grid.L[0]);
        const double cb = std::cos(2 * M_PI * r[1] / grid.L[1]);
        ra[g] = 0.12 + 0.02 * ca;
        rb[g] = 0.08 + 0.015 * cb;
        ba[g] = 0.01 * ca;
        bb[g] = 0.01 * cb;
    }
    using ATV::cpu::gpw::xc_grid_gga_spin;
    using ATV::cpu::xc::XCType;
    using ATV::electronic::XcOrder;
    const auto first =
        xc_grid_gga_spin(grid, ra, rb, XCType::PBE, XcOrder::First);
    const auto energy =
        xc_grid_gga_spin(grid, ra, rb, XCType::PBE, XcOrder::Energy);
    EXPECT_DOUBLE_EQ(first.e_xc, energy.e_xc);
    double analytic = 0;
    std::vector<double> ap(n), am(n), bp(n), bm(n);
    constexpr double h = 1e-4;
    for (std::size_t g = 0; g < n; ++g) {
        analytic +=
            grid.weight() * (first.vxc_a[g] * ba[g] + first.vxc_b[g] * bb[g]);
        ap[g] = ra[g] + h * ba[g];
        am[g] = ra[g] - h * ba[g];
        bp[g] = rb[g] + h * bb[g];
        bm[g] = rb[g] - h * bb[g];
    }
    const double ep =
        xc_grid_gga_spin(grid, ap, bp, XCType::PBE, XcOrder::Energy).e_xc;
    const double em =
        xc_grid_gga_spin(grid, am, bm, XCType::PBE, XcOrder::Energy).e_xc;
    EXPECT_NEAR((ep - em) / (2 * h), analytic, 1e-7);
}
