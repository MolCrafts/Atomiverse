/// @file benchmarks/perf/gpw/vv10_cpu.cpp
/// @brief Periodic VV10 from total density through the real-space potential.
/// A simple cubic array of 64 normalized Gaussian sites on a 32³ mesh.
/// atv_perf run --case gpw.vv10-cpu --threads 16
/// PySCF 2.15.1 _vv10nlc on the same spectral gradients and 17³ inner images,
/// including beta once. The bound in Ha covers the finite-image boundary.
#include <cmath>
#include <numeric>
#include <vector>

#include "../core/perf.h"
#include "atomiverse/cpu/gpw/internal/vdw_df.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::gpw;

ATV_PERF_CASE(s, {"gpw.vv10-cpu", Backend::cpu, Scope::kernel, "Periodic original VV10 energy and potential", {"grid"}})
{
    const UniformGrid grid{{32, 32, 32}, {40., 40., 40.}};
    std::vector<double> rho(grid.npts());
    for (long i = 0; i < grid.npts(); ++i)
    {
        double r[3]{};
        grid.point(i, r);
        double r2 = 0;
        for (double x : r)
        {
            const double dx = std::remainder(x - 5., 10.);
            r2 += dx * dx;
        }
        rho[i] = std::exp(-1.25 * r2);
    }
    const double scale = 64 / (grid.weight() * std::accumulate(rho.begin(), rho.end(), 0.));
    for (double& n : rho)
        n *= scale;
    NonlocalVdwOnGrid result;
    const auto evaluate = [&] { result = nonlocal_vdw_on_grid(grid, rho, ATV::gpw::NonlocalCorrelation::vv10, true); };
    s.warmup(evaluate);
    s.measure(1, "call", evaluate);
    s.check_oracle("energy", result.energy, 0.30936376979337304, 1e-6, 0., "Ha",
                   "PySCF 2.15.1 _vv10nlc, b=5.9 C=0.0093, 64 sites, 40 Bohr cube, 32^3 grid, M=8");
    s.metric("energy", result.energy, "Ha");
    s.metric("grid_points", static_cast<double>(grid.npts()), "count");
    double error = 0;
    for (std::size_t i = 0; i < rho.size(); ++i)
    {
        error =
            std::max(error, std::abs(result.v_r.at(i) - result.v_r.at((i + std::size_t{8} * 32 * 32) % rho.size())));
    }
    s.check_invariant("translation", error, 1e-10, "Ha", "Equivalent sites one lattice spacing apart");
}
} // namespace
