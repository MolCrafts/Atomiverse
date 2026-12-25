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

namespace {
using namespace ATV;
using namespace atv_perf;

// Independent eight-water clusters at 30 A^3 per water. Reuse the sampled
// input, measuring the complete public partition including preparation.
void ensemble(Session& s, decltype(cpu::hirshfeld_charge)& charges) {
    const int count = s.size(s.variant() == "ensemble" ? 2083 : 1);
    if (count < 1)
        throw UsageError("--size must be positive (number of clusters)");
    cpu::Frame frame(24);
    const double side = std::cbrt(30.);
    auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
         z = frame.span(kAtom_z);
    auto species = frame.span(kAtom_atomic_number);
    for (int i = 0; i < 24; ++i) {
        const int water = i / 3;
        species[i] = i % 3 == 0 ? 8 : 1;
        x[i] = side * ((water & 1) - 0.5);
        y[i] = side * (((water >> 1) & 1) - 0.5)
               + (i % 3 == 0   ? 0
                  : i % 3 == 1 ? 0.7572
                               : -0.7572);
        z[i] = side * ((water >> 2) - 0.5) + (i % 3 == 0 ? 0 : -0.5865);
    }
    constexpr int n = 40;
    cpu::DensityGrid grid{n, n, n, -6, -6, -6, 12, 12, 12, {}};
    const double step = grid.lx / n;
    const double norm = std::pow(1 / std::numbers::pi, 1.5);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < n; ++k) {
                double rho = 0;
                for (int a = 0; a < 24; ++a) {
                    const double dx = grid.ox + i * step - x[a],
                                 dy = grid.oy + j * step - y[a],
                                 dz = grid.oz + k * step - z[a];
                    rho += species[a] * norm
                           * std::exp(-(dx * dx + dy * dy + dz * dz)
                                      * units::kAngstromInBohr
                                      * units::kAngstromInBohr);
                }
                grid.rho.push_back(rho);
            }
    const double beta[] = {0, 1, 0, 0, 0, 0, 0, 0, 2};
    std::vector<double> q;
    auto run = [&] {
        for (int i = 0; i < count; ++i)
            q = charges(frame, grid, std::span<const double>{beta});
    };
    s.warmup(run);
    s.measure(count, "cluster", run);
    s.metric("atoms", 24. * count, "count");
    s.metric("points_per_cluster", grid.rho.size(), "count");
    const double electrons =
        std::accumulate(grid.rho.begin(), grid.rho.end(), 0.)
        * std::pow(step * units::kAngstromInBohr, 3);
    s.check_invariant(
        "charge conservation",
        std::abs(std::accumulate(q.begin(), q.end(), 0.) + electrons - 80),
        1e-9, "e", "Eight waters minus the sampled electron count");
}
ATV_PERF_CASE(s, {"observe.hirshfeld-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Gaussian stockholder charges on independent water clusters",
                  {"cluster", "ensemble"}}) {
    ensemble(s, cpu::hirshfeld_charge);
}
#ifdef ATV_HAS_CUDA
ATV_PERF_CASE(s, {"observe.hirshfeld-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "Gaussian stockholder charges on independent water clusters",
                  {"cluster", "ensemble"}}) {
    ensemble(s, ATV::cuda::hirshfeld_charge);
}
#endif
} // namespace
