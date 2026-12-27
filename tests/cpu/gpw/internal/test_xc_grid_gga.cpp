/// @file tests/cpu/gpw/internal/test_xc_grid_gga.cpp
/// @brief Unit tests of cpu/gpw/internal/xc_grid_gga.h: the GGA XC energy and
///        potential on the grid (`xc_grid_gga` and its per-functional
///        wrappers, closed-shell and spin-resolved): LDA limit at constant
///        density, activation on a nonuniform density, spin collapse, and
///        functional-derivative consistency.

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
} // namespace

// Constant density => grad rho = 0 => PBE reduces to its LDA limit and the
// divergence term vanishes.
TEST(XcGridGga, XcGridPbeReducesToLdaLimitOnConstantDensity) {
    const double cell[3] = {8.0, 8.0, 8.0};
    UniformGrid grid = make_uniform_grid(cell, 150.0);
    const double rho0 = 0.2;
    std::vector<double> rho(static_cast<std::size_t>(grid.npts()), rho0);

    XcOnGrid xc = xc_grid_pbe(grid, rho);

    const ATV::cpu::xc::XCOutput ref = ATV::cpu::xc::evaluate_xc(
        ATV::cpu::xc::XCType::PBE, 0.5 * rho0, 0.5 * rho0, 0, 0, 0);
    const double volume = cell[0] * cell[1] * cell[2];
    EXPECT_NEAR(xc.e_xc, volume * ref.energy_density,
                1e-9 * std::abs(volume * ref.energy_density));
    // grad = 0 -> potential is purely the local vrho.
    EXPECT_NEAR(xc.vxc_r[0], ref.vrho_alpha, 1e-9);
    EXPECT_NEAR(xc.vxc_r[grid.npts() / 2], ref.vrho_alpha, 1e-9);
}

TEST(XcGridGga, XcGridPbesolMatchesPbeOnConstantDensity) {
    using ATV::cpu::gpw::xc_grid_pbesol;
    const double cell[3] = {8.0, 8.0, 8.0};
    UniformGrid grid = make_uniform_grid(cell, 150.0);
    const double rho0 = 0.2;
    std::vector<double> rho(static_cast<std::size_t>(grid.npts()), rho0);

    XcOnGrid pbe = xc_grid_pbe(grid, rho);
    XcOnGrid sol = xc_grid_pbesol(grid, rho);
    EXPECT_NEAR(sol.e_xc, pbe.e_xc, 1e-12 * std::max(1.0, std::abs(pbe.e_xc)));
    EXPECT_NEAR(sol.vxc_r[0], pbe.vxc_r[0], 1e-12);

    const ATV::cpu::xc::XCOutput ref = ATV::cpu::xc::evaluate_xc(
        ATV::cpu::xc::XCType::PBEsol, 0.5 * rho0, 0.5 * rho0, 0, 0, 0);
    const double volume = cell[0] * cell[1] * cell[2];
    EXPECT_NEAR(sol.e_xc, volume * ref.energy_density,
                1e-9 * std::abs(volume * ref.energy_density));
}

// BLYP at σ=0 must match evaluate_xc(BLYP) LDA limit (B88+LYP at zero grad).
TEST(XcGridGga, XcGridBlypReducesToLdaLimitOnConstantDensity) {
    using ATV::cpu::gpw::xc_grid_blyp;
    const double cell[3] = {8.0, 8.0, 8.0};
    UniformGrid grid = make_uniform_grid(cell, 150.0);
    const double rho0 = 0.2;
    std::vector<double> rho(static_cast<std::size_t>(grid.npts()), rho0);

    XcOnGrid xc = xc_grid_blyp(grid, rho);
    const ATV::cpu::xc::XCOutput ref = ATV::cpu::xc::evaluate_xc(
        ATV::cpu::xc::XCType::BLYP, 0.5 * rho0, 0.5 * rho0, 0, 0, 0);
    const double volume = cell[0] * cell[1] * cell[2];
    EXPECT_NEAR(xc.e_xc, volume * ref.energy_density,
                1e-9 * std::abs(volume * ref.energy_density));
    EXPECT_NEAR(xc.vxc_r[0], ref.vrho_alpha, 1e-9);
}

// Nonuniform density: BLYP and PBE GGA energies must differ (activation gate).
TEST(XcGridGga, XcGridBlypDiffersFromPbeOnGaussian) {
    using ATV::cpu::gpw::xc_grid_blyp;
    const double cell[3] = {10.0, 10.0, 10.0};
    UniformGrid grid = make_uniform_grid(cell, 200.0);
    const double c[3] = {5.0, 5.0, 5.0};
    std::vector<double> rho = gaussian_density(grid, c, 0.8, 1.0);
    XcOnGrid pbe = xc_grid_pbe(grid, rho);
    XcOnGrid blyp = xc_grid_blyp(grid, rho);
    EXPECT_TRUE(std::isfinite(blyp.e_xc));
    EXPECT_LT(blyp.e_xc, 0.0);
    EXPECT_GT(std::abs(blyp.e_xc - pbe.e_xc), 1e-6)
        << "BLYP inactive? |dE|=" << std::abs(blyp.e_xc - pbe.e_xc);
}

// revPBE at σ=0 matches evaluate_xc(RevPBE) LDA limit (= PBE LDA base).
TEST(XcGridGga, XcGridRevpbeMatchesPbeOnConstantDensity) {
    using ATV::cpu::gpw::xc_grid_revpbe;
    const double cell[3] = {8.0, 8.0, 8.0};
    UniformGrid grid = make_uniform_grid(cell, 150.0);
    const double rho0 = 0.2;
    std::vector<double> rho(static_cast<std::size_t>(grid.npts()), rho0);

    XcOnGrid pbe = xc_grid_pbe(grid, rho);
    XcOnGrid rev = xc_grid_revpbe(grid, rho);
    EXPECT_NEAR(rev.e_xc, pbe.e_xc, 1e-12 * std::max(1.0, std::abs(pbe.e_xc)));
    EXPECT_NEAR(rev.vxc_r[0], pbe.vxc_r[0], 1e-12);

    const ATV::cpu::xc::XCOutput ref = ATV::cpu::xc::evaluate_xc(
        ATV::cpu::xc::XCType::RevPBE, 0.5 * rho0, 0.5 * rho0, 0, 0, 0);
    const double volume = cell[0] * cell[1] * cell[2];
    EXPECT_NEAR(rev.e_xc, volume * ref.energy_density,
                1e-9 * std::abs(volume * ref.energy_density));
}

// Nonuniform density: revPBE and PBE must differ (κ activation gate).
TEST(XcGridGga, XcGridRevpbeDiffersFromPbeOnGaussian) {
    using ATV::cpu::gpw::xc_grid_revpbe;
    const double cell[3] = {10.0, 10.0, 10.0};
    UniformGrid grid = make_uniform_grid(cell, 200.0);
    const double c[3] = {5.0, 5.0, 5.0};
    std::vector<double> rho = gaussian_density(grid, c, 0.8, 1.0);
    XcOnGrid pbe = xc_grid_pbe(grid, rho);
    XcOnGrid rev = xc_grid_revpbe(grid, rho);
    EXPECT_TRUE(std::isfinite(rev.e_xc));
    EXPECT_LT(rev.e_xc, 0.0);
    EXPECT_GT(std::abs(rev.e_xc - pbe.e_xc), 1e-6)
        << "revPBE inactive? |dE|=" << std::abs(rev.e_xc - pbe.e_xc);
}

// RPBE at σ=0 matches evaluate_xc(RPBE) LDA limit (= PBE LDA base).
TEST(XcGridGga, XcGridRpbeMatchesPbeOnConstantDensity) {
    using ATV::cpu::gpw::xc_grid_rpbe;
    const double cell[3] = {8.0, 8.0, 8.0};
    UniformGrid grid = make_uniform_grid(cell, 150.0);
    const double rho0 = 0.2;
    std::vector<double> rho(static_cast<std::size_t>(grid.npts()), rho0);

    XcOnGrid pbe = xc_grid_pbe(grid, rho);
    XcOnGrid rpbe = xc_grid_rpbe(grid, rho);
    EXPECT_NEAR(rpbe.e_xc, pbe.e_xc, 1e-12 * std::max(1.0, std::abs(pbe.e_xc)));
    EXPECT_NEAR(rpbe.vxc_r[0], pbe.vxc_r[0], 1e-12);

    const ATV::cpu::xc::XCOutput ref = ATV::cpu::xc::evaluate_xc(
        ATV::cpu::xc::XCType::RPBE, 0.5 * rho0, 0.5 * rho0, 0, 0, 0);
    const double volume = cell[0] * cell[1] * cell[2];
    EXPECT_NEAR(rpbe.e_xc, volume * ref.energy_density,
                1e-9 * std::abs(volume * ref.energy_density));
}

// Nonuniform density: RPBE and PBE must differ (exponential F_x gate).
TEST(XcGridGga, XcGridRpbeDiffersFromPbeOnGaussian) {
    using ATV::cpu::gpw::xc_grid_rpbe;
    const double cell[3] = {10.0, 10.0, 10.0};
    UniformGrid grid = make_uniform_grid(cell, 200.0);
    const double c[3] = {5.0, 5.0, 5.0};
    std::vector<double> rho = gaussian_density(grid, c, 0.8, 1.0);
    XcOnGrid pbe = xc_grid_pbe(grid, rho);
    XcOnGrid rpbe = xc_grid_rpbe(grid, rho);
    EXPECT_TRUE(std::isfinite(rpbe.e_xc));
    EXPECT_LT(rpbe.e_xc, 0.0);
    EXPECT_GT(std::abs(rpbe.e_xc - pbe.e_xc), 1e-6)
        << "RPBE inactive? |dE|=" << std::abs(rpbe.e_xc - pbe.e_xc);
}

TEST(XcGridGga, XcGridPbeEnergyIsNegativeOnGaussian) {
    const double cell[3] = {10.0, 10.0, 10.0};
    UniformGrid grid = make_uniform_grid(cell, 200.0);
    const double c[3] = {5.0, 5.0, 5.0};
    std::vector<double> rho = gaussian_density(grid, c, 0.8, 1.0);
    XcOnGrid xc = xc_grid_pbe(grid, rho);
    EXPECT_TRUE(std::isfinite(xc.e_xc));
    EXPECT_LT(xc.e_xc, 0.0);
}

// Spin-resolved BLYP differs from spin-PBE on polarized densities.
TEST(XcGridGga, XcGridBlypSpinDiffersFromPbeSpinOnPolarizedGaussian) {
    using ATV::cpu::gpw::xc_grid_blyp_spin;
    using ATV::cpu::gpw::xc_grid_pbe_spin;
    const double cell[3] = {10.0, 10.0, 10.0};
    UniformGrid grid = make_uniform_grid(cell, 200.0);
    const double c[3] = {5.0, 5.0, 5.0};
    std::vector<double> rho = gaussian_density(grid, c, 0.8, 1.0);
    std::vector<double> ra(rho.size()), rb(rho.size());
    for (std::size_t g = 0; g < rho.size(); ++g) {
        ra[g] = 0.55 * rho[g];
        rb[g] = 0.45 * rho[g];
    }
    auto blyp = xc_grid_blyp_spin(grid, ra, rb);
    auto pbe = xc_grid_pbe_spin(grid, ra, rb);
    EXPECT_TRUE(std::isfinite(blyp.e_xc));
    EXPECT_GT(std::abs(blyp.e_xc - pbe.e_xc), 1e-6);
}

// Spin-resolved BLYP collapses to closed-shell BLYP at equal spins.
TEST(XcGridGga, XcGridBlypSpinCollapsesToClosedShell) {
    using ATV::cpu::gpw::xc_grid_blyp;
    using ATV::cpu::gpw::xc_grid_blyp_spin;
    const double cell[3] = {10.0, 10.0, 10.0};
    UniformGrid grid = make_uniform_grid(cell, 200.0);
    const double c[3] = {5.0, 5.0, 5.0};
    std::vector<double> rho = gaussian_density(grid, c, 0.8, 1.0);
    std::vector<double> ra(rho.size()), rb(rho.size());
    for (std::size_t g = 0; g < rho.size(); ++g) {
        ra[g] = 0.5 * rho[g];
        rb[g] = 0.5 * rho[g];
    }
    auto uni = xc_grid_blyp(grid, rho);
    auto spin = xc_grid_blyp_spin(grid, ra, rb);
    EXPECT_NEAR(uni.e_xc, spin.e_xc, 1e-9 * std::max(1.0, std::abs(uni.e_xc)));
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

TEST(XcGridGga, XcGridPbeSpinCollapsesToClosedShell) {
    using ATV::cpu::gpw::xc_grid_pbe_spin;
    const double cell[3] = {8.0, 8.0, 8.0};
    UniformGrid grid = make_uniform_grid(cell, 120.0);
    const double c[3] = {4.0, 4.0, 4.0};
    std::vector<double> rho = gaussian_density(grid, c, 0.8, 1.0);
    std::vector<double> ra(rho.size()), rb(rho.size());
    for (std::size_t g = 0; g < rho.size(); ++g) {
        ra[g] = 0.5 * rho[g];
        rb[g] = 0.5 * rho[g];
    }
    XcOnGrid uni = xc_grid_pbe(grid, rho);
    auto spin = xc_grid_pbe_spin(grid, ra, rb);
    EXPECT_NEAR(uni.e_xc, spin.e_xc, 1e-9 * std::max(1.0, std::abs(uni.e_xc)));
    for (long g = 0; g < grid.npts(); ++g) {
        EXPECT_NEAR(uni.vxc_r[static_cast<std::size_t>(g)],
                    spin.vxc_a[static_cast<std::size_t>(g)], 1e-8);
        EXPECT_NEAR(spin.vxc_a[static_cast<std::size_t>(g)],
                    spin.vxc_b[static_cast<std::size_t>(g)], 1e-12);
    }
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

// OptB88VdW at σ=0 matches evaluate_xc (optB88-x + PW92).
TEST(XcGridGga, XcGridOptb88VdwReducesToLdaLimitOnConstantDensity) {
    using ATV::cpu::gpw::xc_grid_optb88_vdw;
    const double cell[3] = {8.0, 8.0, 8.0};
    UniformGrid grid = make_uniform_grid(cell, 150.0);
    const double rho0 = 0.2;
    std::vector<double> rho(static_cast<std::size_t>(grid.npts()), rho0);

    XcOnGrid xc = xc_grid_optb88_vdw(grid, rho);
    const ATV::cpu::xc::XCOutput ref = ATV::cpu::xc::evaluate_xc(
        ATV::cpu::xc::XCType::OptB88VdW, 0.5 * rho0, 0.5 * rho0, 0, 0, 0);
    const double volume = cell[0] * cell[1] * cell[2];
    EXPECT_NEAR(xc.e_xc, volume * ref.energy_density,
                1e-9 * std::abs(volume * ref.energy_density));
    EXPECT_NEAR(xc.vxc_r[0], ref.vrho_alpha, 1e-9);
}

// Nonuniform density: OptB88VdW differs from PBE (activation).
TEST(XcGridGga, XcGridOptb88VdwDiffersFromPbeOnGaussian) {
    using ATV::cpu::gpw::xc_grid_optb88_vdw;
    const double cell[3] = {10.0, 10.0, 10.0};
    UniformGrid grid = make_uniform_grid(cell, 200.0);
    const double c[3] = {5.0, 5.0, 5.0};
    std::vector<double> rho = gaussian_density(grid, c, 0.8, 1.0);
    XcOnGrid pbe = xc_grid_pbe(grid, rho);
    XcOnGrid opt = xc_grid_optb88_vdw(grid, rho);
    EXPECT_TRUE(std::isfinite(opt.e_xc));
    EXPECT_LT(opt.e_xc, 0.0);
    EXPECT_GT(std::abs(opt.e_xc - pbe.e_xc), 1e-6)
        << "OptB88VdW inactive? |dE|=" << std::abs(opt.e_xc - pbe.e_xc);
}

// Spin-resolved OptB88VdW differs from spin-PBE on polarized densities.
TEST(XcGridGga, XcGridOptb88VdwSpinDiffersFromPbeSpinOnPolarizedGaussian) {
    using ATV::cpu::gpw::xc_grid_optb88_vdw_spin;
    using ATV::cpu::gpw::xc_grid_pbe_spin;
    const double cell[3] = {10.0, 10.0, 10.0};
    UniformGrid grid = make_uniform_grid(cell, 200.0);
    const double c[3] = {5.0, 5.0, 5.0};
    std::vector<double> rho = gaussian_density(grid, c, 0.8, 1.0);
    std::vector<double> ra(rho.size()), rb(rho.size());
    for (std::size_t g = 0; g < rho.size(); ++g) {
        ra[g] = 0.55 * rho[g];
        rb[g] = 0.45 * rho[g];
    }
    auto opt = xc_grid_optb88_vdw_spin(grid, ra, rb);
    auto pbe = xc_grid_pbe_spin(grid, ra, rb);
    EXPECT_TRUE(std::isfinite(opt.e_xc));
    EXPECT_GT(std::abs(opt.e_xc - pbe.e_xc), 1e-6)
        << "OptB88VdW spin inactive? |dE|=" << std::abs(opt.e_xc - pbe.e_xc);
}

// Spin-resolved OptB88VdW collapses to closed-shell at equal spins.
TEST(XcGridGga, XcGridOptb88VdwSpinCollapsesToClosedShell) {
    using ATV::cpu::gpw::xc_grid_optb88_vdw;
    using ATV::cpu::gpw::xc_grid_optb88_vdw_spin;
    const double cell[3] = {10.0, 10.0, 10.0};
    UniformGrid grid = make_uniform_grid(cell, 200.0);
    const double c[3] = {5.0, 5.0, 5.0};
    std::vector<double> rho = gaussian_density(grid, c, 0.8, 1.0);
    std::vector<double> ra(rho.size()), rb(rho.size());
    for (std::size_t g = 0; g < rho.size(); ++g) {
        ra[g] = 0.5 * rho[g];
        rb[g] = 0.5 * rho[g];
    }
    auto uni = xc_grid_optb88_vdw(grid, rho);
    auto spin = xc_grid_optb88_vdw_spin(grid, ra, rb);
    EXPECT_NEAR(uni.e_xc, spin.e_xc, 1e-9 * std::max(1.0, std::abs(uni.e_xc)));
}
