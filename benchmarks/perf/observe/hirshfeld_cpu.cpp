#include "../harness/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/hirshfeld.h"

#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/observe/hirshfeld.cuh"
#endif

#include <cmath>
#include <numbers>
#include <numeric>

namespace
{
using namespace ATV;
using namespace atv_perf;

// Water clusters at 30 A^3 per water. Reuse the sampled
// input, measuring the complete public partition including preparation.
void ensemble(Session& s, decltype(cpu::hirshfeld_charge)& charges)
{
    const bool compact = s.variant() == "compact";
    const int edge = compact ? s.size(8) : 2;
    if (edge < 1 || edge > 894)
        throw UsageError("--size must give a positive water cube fitting int atom indices");
    const int waters = edge * edge * edge;
    const int count = compact ? 1 : s.size(s.variant() == "ensemble" ? 2083 : 1);
    if (count < 1)
        throw UsageError("--size must be positive (number of clusters)");
    cpu::Frame frame(3 * waters);
    const double side = std::cbrt(30.);
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto z = frame.span(kAtom_z);
    auto species = frame.span(kAtom_atomic_number);
    for (int i = 0; i < 3 * waters; ++i)
    {
        const int water = i / 3;
        const int layer = water / (edge * edge);
        species[i] = i % 3 == 0 ? 8 : 1;
        x[i] = side * (water % edge - (edge - 1) * .5);
        y[i] = side * (water / edge % edge - (edge - 1) * .5) + (i % 3 == 0 ? 0 : i % 3 == 1 ? 0.7572 : -0.7572);
        z[i] = side * (layer - (edge - 1) * .5) + (i % 3 == 0 ? 0 : -0.5865);
    }
    // At fixed 0.3 Å spacing the compact grid grows with the molecule.
    const double step = 0.3;
    const int n = compact ? static_cast<int>(std::ceil((edge * side + 6) / step)) : 40;
    const double length = n * step;
    const double origin = -length / 2;
    cpu::DensityGrid grid{n, n, n, origin, origin, origin, length, length, length, {}};
    grid.rho.resize(static_cast<std::size_t>(n) * n * n);
    // Identical water orientations let us factor the lattice sum into
    // three 1D sums per site instead of visiting every atom per sample.
    const double norm = std::pow(1 / std::numbers::pi, 1.5);
    for (int site = 0; site < 3; ++site)
    {
        std::vector<double> gx(n);
        std::vector<double> gy(n);
        std::vector<double> gz(n);
        for (int i = 0; i < n; ++i)
        {
            auto gaussian = [&](double center) {
                const double d = (origin + i * step - center) * units::kAngstromInBohr;
                return std::exp(-d * d);
            };
            for (int a = 0; a < edge; ++a)
            {
                gx[i] += gaussian(x[3 * a + site]);
                gy[i] += gaussian(y[3 * a * edge + site]);
                gz[i] += gaussian(z[3 * a * edge * edge + site]);
            }
        }
        std::size_t index = 0;
        for (double u : gx)
        {
            for (double v : gy)
            {
                for (double w : gz)
                    grid.rho[index++] += species[site] * norm * u * v * w;
            }
        }
    }
    const double beta[] = {0, 1, 0, 0, 0, 0, 0, 0, 2};
    std::vector<double> q;
    auto run = [&] {
        for (int i = 0; i < count; ++i)
            q = charges(frame, grid, std::span<const double>{beta});
    };
    s.warmup(run);
    s.measure(count, "cluster", run);
    s.metric("atoms", 3. * waters * count, "count");
    s.metric("points_per_cluster", grid.rho.size(), "count");
    const double electrons = static_cast<double>(std::accumulate(grid.rho.begin(), grid.rho.end(), 0.L)) *
                             std::pow(step * units::kAngstromInBohr, 3);
    s.check_invariant("charge conservation",
                      std::abs(std::accumulate(q.begin(), q.end(), 0.) + electrons - 10. * waters), 1e-9, "e",
                      "Nuclear charge minus the sampled electron count");
}
ATV_PERF_CASE(s, {"observe.hirshfeld-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Gaussian stockholder charges on water clusters",
                  {"cluster", "ensemble", "compact"}})
{
    ensemble(s, cpu::hirshfeld_charge);
}
#ifdef ATV_HAS_CUDA
ATV_PERF_CASE(s, {"observe.hirshfeld-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "Gaussian stockholder charges on water clusters",
                  {"cluster", "ensemble", "compact"}})
{
    ensemble(s, ATV::cuda::hirshfeld_charge);
}
#endif
} // namespace
