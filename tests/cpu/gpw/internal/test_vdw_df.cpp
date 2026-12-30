/// @file tests/cpu/gpw/internal/test_vdw_df.cpp
/// @brief Unit tests of cpu/gpw/internal/vdw_df.h: `NonlocalGrid::evaluate`,
///        the nonlocal RPS functional: demand, derivative and parallel identities
///        on a tiny analytic periodic density. No SCF or external process.
#include <array>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/internal/vdw_df.h"
#include "cpu/gpw/internal/thread_width_helpers.h"

namespace
{
using namespace ATV::cpu::gpw;
using ATV::gpw::NonlocalCorrelation;
TEST(VdwDf, NonlocalVdwOnGridEnergyAgreesAcrossDemandAndThreadWidths)
{
    const atv_test::gpw::WidthRestorer restorer;
    UniformGrid grid;
    for (int d = 0; d < 3; ++d)
    {
        grid.n[d] = 6;
        grid.L[d] = 6.0;
    }
    std::vector<double> rho(grid.npts());
    for (long g = 0; g < grid.npts(); ++g)
    {
        double r[3];
        grid.point(g, r);
        rho[g] = 0.07 + 0.005 * std::cos(2 * M_PI * r[0] / 6.0) + 0.003 * std::sin(2 * M_PI * r[1] / 6.0);
    }
    for (const auto kind : {NonlocalCorrelation::vdw_df, NonlocalCorrelation::vdw_df2, NonlocalCorrelation::rvv10})
    {
        SCOPED_TRACE(static_cast<int>(kind));
        atv_test::gpw::set_width(1);
        const auto energy = internal::NonlocalGrid(grid, kind).evaluate(rho, false);
        const auto first = internal::NonlocalGrid(grid, kind).evaluate(rho, true);
        EXPECT_TRUE(energy.v_r.empty());
        ASSERT_EQ(first.v_r.size(), rho.size());
        EXPECT_TRUE(std::isfinite(first.energy));
        EXPECT_GT(std::abs(first.energy), 1e-8);
        EXPECT_DOUBLE_EQ(energy.energy, first.energy);
        atv_test::gpw::set_width(8);
        const auto parallel = internal::NonlocalGrid(grid, kind).evaluate(rho, true);
        EXPECT_DOUBLE_EQ(parallel.energy, first.energy);
        for (std::size_t g = 0; g < rho.size(); ++g)
            EXPECT_DOUBLE_EQ(parallel.v_r[g], first.v_r[g]) << "grid point " << g;
    }
}

TEST(VdwDf, NonlocalVdwOnGridPotentialIsEnergyDirectionalDerivative)
{
    const atv_test::gpw::WidthRestorer restorer;
    atv_test::gpw::set_width(1);
    UniformGrid grid;
    for (int d = 0; d < 3; ++d)
    {
        grid.n[d] = 6;
        grid.L[d] = 6.0;
    }
    std::vector<double> rho(grid.npts());
    std::vector<double> direction(grid.npts());
    constexpr double h = 1e-6;
    for (long g = 0; g < grid.npts(); ++g)
    {
        double r[3];
        grid.point(g, r);
        rho[g] = 0.07 + 0.005 * std::cos(2 * M_PI * r[0] / 6.0) + 0.003 * std::sin(2 * M_PI * r[1] / 6.0);
        direction[g] = 0.1 + 0.3 * std::cos(2 * M_PI * r[0] / 6.0) + 0.2 * std::sin(2 * M_PI * r[2] / 6.0);
    }
    auto plus = rho;
    auto minus = rho;
    for (std::size_t g = 0; g < rho.size(); ++g)
    {
        plus[g] += h * direction[g];
        minus[g] -= h * direction[g];
    }
    for (const auto kind : {NonlocalCorrelation::vdw_df, NonlocalCorrelation::vdw_df2, NonlocalCorrelation::rvv10})
    {
        SCOPED_TRACE(static_cast<int>(kind));
        const auto first = internal::NonlocalGrid(grid, kind).evaluate(rho, true);
        const double ep = internal::NonlocalGrid(grid, kind).evaluate(plus, false).energy;
        const double em = internal::NonlocalGrid(grid, kind).evaluate(minus, false).energy;
        double derivative = 0;
        for (std::size_t g = 0; g < rho.size(); ++g)
            derivative += first.v_r[g] * direction[g] * grid.weight();
        EXPECT_NEAR(derivative, (ep - em) / (2 * h), 2e-6);
    }
}

TEST(VdwDf, FinishNonlocalReplacesOnlyTheTrialEnergy)
{
    const UniformGrid grid{{4, 4, 4}, {8., 8., 8.}};
    const std::vector<double> rho(grid.npts(), 0.02);
    for (const auto kind : {NonlocalCorrelation::vdw_df, NonlocalCorrelation::vdw_df2, NonlocalCorrelation::rvv10,
                            NonlocalCorrelation::vv10})
    {
        GpwResult result;
        result.e_nonlocal = 0.42;
        result.e_disp = 0.25;
        result.energy_ha = -1.75;
        const auto final = internal::NonlocalGrid(grid, kind).evaluate(rho, true);
        internal::NonlocalGrid(grid, kind).finish(result, rho);
        EXPECT_NEAR(result.energy_ha, -2 + final.energy, 1e-14);
        EXPECT_DOUBLE_EQ(result.e_disp, final.energy);
        EXPECT_EQ(result.e_nonlocal, 0.42);
        if (kind == NonlocalCorrelation::vv10)
        {
            EXPECT_EQ(result.vv10_density, rho);
            EXPECT_EQ(result.vv10_potential, final.v_r);
        }
        else
        {
            EXPECT_FALSE(result.vv10_shape);
            EXPECT_TRUE(result.vv10_density.empty());
            EXPECT_TRUE(result.vv10_potential.empty());
        }
    }
}
} // namespace
