/// @file tests/cpu/gpw/internal/test_mt_poisson.cpp
/// @brief Unit tests of cpu/gpw/internal/mt_poisson.h: the Martyna–Tuckerman
///        Poisson solver `solve_poisson_mt` matches the analytic isolated
///        Gaussian potential/energy and is box-size independent.
///
/// A normalized Gaussian charge rho(r) = (2 pi s^2)^{-3/2} exp(-r^2/2s^2) has the
/// exact open-boundary potential V(r) = erf(r/(sqrt2 s))/r and self-energy
/// E = 1/(2 s sqrt(pi)). The isolated solver must reproduce both, while
/// the bare periodic solver (G=0 dropped) gives a box-dependent answer.

#include <array>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/mt_poisson.h"
#include "atomiverse/cpu/gpw/internal/poisson_fft.h"

using ATV::cpu::gpw::make_uniform_grid;
using ATV::cpu::gpw::PoissonResult;
using ATV::cpu::gpw::solve_poisson;
using ATV::cpu::gpw::solve_poisson_mt;
using ATV::cpu::gpw::UniformGrid;

namespace {

// Normalized Gaussian charge of width sigma centered in the box, on the grid.
std::vector<double> gaussian_density(const UniformGrid& g, double sigma,
                                     const std::array<double, 3>& offset = {
                                         0, 0, 0}) {
    const double c[3] = {g.origin[0] + 0.5 * g.L[0] + offset[0],
                         g.origin[1] + 0.5 * g.L[1] + offset[1],
                         g.origin[2] + 0.5 * g.L[2] + offset[2]};
    const double s2 = sigma * sigma;
    const double norm = std::pow(2.0 * M_PI * s2, -1.5);
    std::vector<double> rho(static_cast<std::size_t>(g.npts()));
    for (long i = 0; i < g.npts(); ++i) {
        double r[3];
        g.point(i, r);
        const double d2 = (r[0] - c[0]) * (r[0] - c[0])
                          + (r[1] - c[1]) * (r[1] - c[1])
                          + (r[2] - c[2]) * (r[2] - c[2]);
        rho[static_cast<std::size_t>(i)] = norm * std::exp(-d2 / (2.0 * s2));
    }
    return rho;
}

double analytic_self_energy(double sigma) {
    return 1.0 / (2.0 * sigma * std::sqrt(M_PI));
}

} // namespace

TEST(MtPoisson, SolvePoissonMtMatchesAnalyticGaussianPotential) {
    const double L = 16.0, sigma = 1.0;
    const double cell[3] = {L, L, L};
    // These cutoffs give 72 and 75 points per axis.
    for (double cutoff : {192.0, 200.0}) {
        SCOPED_TRACE(cutoff);
        UniformGrid g = make_uniform_grid(cell, cutoff);
        const std::vector<double> rho = gaussian_density(g, sigma);

        const PoissonResult mt = solve_poisson_mt(g, rho);

        // Sample along x at the grid rows nearest the Gaussian center. An odd
        // grid has no point exactly at the center of the cell.
        const int n = g.n[0];
        const int half = n / 2;
        double max_rel = 0.0;
        for (int di = 2; di < n / 2; ++di) {
            const long idx =
                (static_cast<long>(half + di) * n + half) * n + half;
            double point[3];
            g.point(idx, point);
            const double r = std::hypot(point[0] - L / 2, point[1] - L / 2,
                                        point[2] - L / 2);
            if (r > 0.6 * 0.5 * L)
                break;
            const double v_num = mt.v_r[static_cast<std::size_t>(idx)];
            const double v_ana = std::erf(r / (std::sqrt(2.0) * sigma)) / r;
            max_rel =
                std::max(max_rel, std::abs(v_num - v_ana) / std::abs(v_ana));
        }
        EXPECT_LT(max_rel, 5e-3) << "max rel potential error = " << max_rel;

        // Self-energy.
        const double e_ana = analytic_self_energy(sigma);
        EXPECT_NEAR(mt.e_hartree, e_ana, 5e-3 * e_ana)
            << "E_mt=" << mt.e_hartree << " analytic=" << e_ana;
    }
}

TEST(MtPoisson, SolvePoissonMtIsBoxSizeIndependentUnlikePeriodic) {
    const double sigma = 1.0;
    const double e_ana = analytic_self_energy(sigma);

    double e_mt[2], e_per[2];
    int k = 0;
    for (double L : {16.0, 24.0}) {
        const double cell[3] = {L, L, L};
        UniformGrid g = make_uniform_grid(cell, 200.0);
        const std::vector<double> rho = gaussian_density(g, sigma);
        e_mt[k] = solve_poisson_mt(g, rho).e_hartree;
        e_per[k] = solve_poisson(g, rho).e_hartree; // periodic, neutralizing bg
        ++k;
    }

    // MT energy is box-independent and matches the analytic isolated value.
    EXPECT_NEAR(e_mt[0], e_ana, 5e-3 * e_ana);
    EXPECT_NEAR(e_mt[1], e_ana, 5e-3 * e_ana);
    EXPECT_NEAR(e_mt[0], e_mt[1], 5e-3 * e_ana) << "MT drifts with box size";

    // The periodic solver drifts with box size and is the wrong (non-isolated)
    // value — confirming MT is doing something different and correct.
    EXPECT_GT(std::abs(e_per[0] - e_per[1]), std::abs(e_mt[0] - e_mt[1]));
}

TEST(MtPoisson, SolvePoissonMtRetainsInteractionBeyondInscribedSphere) {
    const double cell[3] = {24, 24, 24};
    const auto g = make_uniform_grid(cell, 100);
    // Width keeps pair-density tails negligible at half-cell separations;
    // MT, like CP2K, requires vacuum padding along each Cartesian axis.
    const double sigma = 0.4, shift = 4.8;
    auto rho = gaussian_density(g, sigma, {-shift, -shift, 0});
    const auto other = gaussian_density(g, sigma, {shift, shift, 0});
    for (std::size_t i = 0; i < rho.size(); ++i)
        rho[i] += other[i];
    // Each Cartesian separation fits inside half the box, while the diagonal
    // separation exceeds its inscribed sphere. Isolated electrostatics must
    // retain the analytic interaction between the two normalized Gaussians.
    const double distance = 2 * std::sqrt(2.0) * shift;
    const double expected = 2 * analytic_self_energy(sigma)
                            + std::erf(distance / (2 * sigma)) / distance;
    EXPECT_NEAR(solve_poisson_mt(g, rho).e_hartree, expected, 1e-5);
}

TEST(MtPoisson, MtMultiplierCachesPhysicalModesAndTracksCell) {
    using ATV::cpu::gpw::internal::mt_multiplier;
    UniformGrid grid{{9, 12, 11}, {10, 14, 12}};
    const auto modes = mt_multiplier(grid);
    ASSERT_EQ(modes.size(), 9 * 12 * 6);
    EXPECT_EQ(modes.data(), mt_multiplier(grid).data());
    const double dc = modes.front();
    ASSERT_GT(dc, 0);
    // Uniform dilation scales the Coulomb integral as length squared.
    for (auto& length : grid.L)
        length *= 2;
    EXPECT_NEAR(mt_multiplier(grid).front(), 4 * dc, 1e-12 * dc);
    grid.n[2] = 12;
    EXPECT_EQ(mt_multiplier(grid).size(), 9 * 12 * 7);
}

TEST(MtPoisson, SolvePoissonMtKeepsConstantDensityAcrossRepeatedSolves) {
    const UniformGrid grid{{9, 12, 11}, {10, 14, 12}};
    const double dc = ATV::cpu::gpw::internal::mt_multiplier(grid).front();
    ASSERT_GT(dc, 0);
    for (double density : {0.25, -0.5}) {
        const auto result =
            solve_poisson_mt(grid, std::vector<double>(grid.npts(), density));
        for (double value : result.v_r)
            EXPECT_NEAR(value, density * dc, 1e-12);
        EXPECT_NEAR(result.e_hartree,
                    0.5 * grid.weight() * grid.npts() * density * density * dc,
                    1e-9);
    }
}

TEST(MtPoisson, SolvePoissonMtMatchesOffCenterAnisotropicGaussian) {
    const UniformGrid grid{{65, 72, 80}, {16, 18, 20}, {-1, 2, 3}};
    const auto rho = gaussian_density(grid, 0.8, {0.75, -1.0, 1.25});
    EXPECT_NEAR(solve_poisson_mt(grid, rho).e_hartree,
                analytic_self_energy(0.8), 1e-7);
}
