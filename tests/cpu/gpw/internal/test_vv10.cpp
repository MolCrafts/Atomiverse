/// @file tests/cpu/gpw/internal/test_vv10.cpp
/// @brief Original VV10 on prescribed densities, without an SCF loop.
#include <cmath>
#include <numbers>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/vv10.h"
#include "cpu/gpw/internal/thread_width_helpers.h"

namespace
{
using namespace ATV::cpu::gpw;
using ATV::gpw::NonlocalCorrelation;
constexpr auto kOriginal = NonlocalCorrelation::vv10;

TEST(GpwVv10, NonlocalVdwOnGridMatchesPeriodicPairSums)
{
    // PySCF 2.15.1 dft.numint._vv10nlc (5.9, .0093), FFT gradients
    // (zero Nyquist), inner images [-M,M]^3, M=2,4,8. Last two differ
    // by <1e-9 Ha. E, ∫nV and ∫n cos(2πx/L)V at M=8, β counted once.
    // Two exp(-1.25 r²) peaks at (9 ± d/2,9,9) normalized to 2 electrons.
    struct Pin
    {
        double distance, energy, nv, hv;
    };
    constexpr Pin pins[] = {{3., 0.009593972618468068, 0.009440875813011607, -0.00805086873923708},
                            {6., 0.009684044092336143, 0.009554355343114404, -0.004704213899827288}};
    const UniformGrid grid{{12, 12, 12}, {18., 18., 18.}};
    for (const auto& pin : pins)
    {
        std::vector<double> rho(grid.npts()), wave(grid.npts());
        for (long i = 0; i < grid.npts(); ++i)
        {
            double r[3]{};
            grid.point(i, r);
            wave[i] = std::cos(2 * std::numbers::pi * r[0] / 18);
            for (double sign : {-1., 1.})
            {
                const double x = std::remainder(r[0] - 9 + sign * pin.distance / 2, 18.);
                const double y = r[1] - 9;
                const double z = r[2] - 9;
                rho[i] += std::exp(-1.25 * (x * x + y * y + z * z));
            }
        }
        const double scale = 2 / (grid.weight() * std::accumulate(rho.begin(), rho.end(), 0.));
        for (double& n : rho)
            n *= scale;
        const auto result = nonlocal_vdw_on_grid(grid, rho, kOriginal, true);
        ASSERT_EQ(result.v_r.size(), rho.size());
        double nv = 0, hv = 0;
        for (std::size_t i = 0; i < rho.size(); ++i)
        {
            const double term = grid.weight() * rho[i] * result.v_r[i];
            nv += term;
            hv += wave[i] * term;
        }
        EXPECT_NEAR(result.energy, pin.energy, 1e-6);
        EXPECT_NEAR(nv, pin.nv, 1e-5);
        EXPECT_NEAR(hv, pin.hv, 1e-5);
        EXPECT_GT(std::abs(nonlocal_vdw_on_grid(grid, rho, NonlocalCorrelation::rvv10, false).energy - pin.energy),
                  1e-6);
    }
}
} // namespace
