#include "atomiverse/cpu/gpw/internal/hirshfeld_volumes.h"

#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

using namespace ATV::cpu::gpw;

namespace
{
/// Volume ratios of a two-atom crystal described with `copies`^3 cells.
std::vector<double> ratios(int copies)
{
    constexpr int kPoints = 12;
    const double cell[3] = {5.0, 6.0, 5.5};
    UniformGrid grid;
    for (int k = 0; k < 3; ++k)
    {
        grid.n[k] = kPoints * copies;
        grid.L[k] = cell[k] * copies;
    }
    std::vector<int> Z;
    std::vector<std::array<double, 3>> pos;
    for (int x = 0; x < copies; ++x)
    {
        for (int y = 0; y < copies; ++y)
        {
            for (int z = 0; z < copies; ++z)
            {
                const double shift[3] = {x * cell[0], y * cell[1], z * cell[2]};
                // The first atom lies outside the cell.
                Z.push_back(14);
                pos.push_back({shift[0] - 0.4, shift[1] + 0.3, shift[2]});
                Z.push_back(8);
                pos.push_back({shift[0] + 2.2, shift[1] + 2.9, shift[2] + 2.5});
            }
        }
    }
    std::vector<double> rho(static_cast<std::size_t>(grid.npts()));
    for (long g = 0; g < grid.npts(); ++g)
    {
        double r[3];
        grid.point(g, r);
        rho[static_cast<std::size_t>(g)] = 0.05 * (1.5 + std::cos(2 * std::numbers::pi * r[0] / cell[0]) +
                                                   0.3 * std::sin(2 * std::numbers::pi * r[2] / cell[2]));
    }
    return hirshfeld_volume_ratios(grid, rho, Z, pos, true);
}
} // namespace

TEST(HirshfeldVolumes, SmallCellAgreesWithItsSupercell)
{
    const auto one = ratios(1);
    const auto eight = ratios(2);
    for (std::size_t a = 0; a < eight.size(); ++a)
        EXPECT_NEAR(eight[a], one[a % 2], 1e-11 * one[a % 2]);
}

TEST(HirshfeldVolumes, IsolatedFreeAtomHasRatioOne)
{
    UniformGrid grid;
    for (int k = 0; k < 3; ++k)
    {
        grid.n[k] = 120;
        grid.L[k] = 24.0;
    }
    const std::array<double, 3> center{12.05, 11.93, 12.01};
    std::vector<double> rho(static_cast<std::size_t>(grid.npts()));
    for (long g = 0; g < grid.npts(); ++g)
    {
        double r[3];
        grid.point(g, r);
        rho[static_cast<std::size_t>(g)] =
            hirshfeld_rho_free(8, std::hypot(r[0] - center[0], r[1] - center[1], r[2] - center[2]));
    }
    EXPECT_NEAR(hirshfeld_volume_ratios(grid, rho, {8}, {center}, false)[0], 1, 1e-4);
}
