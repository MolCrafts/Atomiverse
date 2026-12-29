/// @brief Eight soft-core states evaluated on 64 snapshots, eight from each source.
/// atv_perf run --case sampling.mbar-reduced-cpu --threads 1 --repeats 1
/// 50,653 atoms at reduced density 0.8, cutoff 2.5 sigma, skin 0.3 sigma.
/// On an AMD EPYC 9655, alternate five warm runs each with OpenMM 8.6.1.dev-b399af4
/// CPU CustomNonbondedForce, one thread per program. Best times for all 512 evaluations
/// were 13.871160 s for native Evaluate and 24.125387 s for OpenMM. In a separate
/// alternating series, Python reduced_potentials took 15.489570 s and OpenMM 25.685109 s.
#include "../core/perf.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"
#include "soft_core_liquid.h"

#include <array>
#include <string>
#include <utility>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"sampling.mbar-reduced-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Reduced potentials for eight soft-core target states on 64 liquid snapshots",
                  {"lj"}})
{
    constexpr std::array targets{std::pair{.15, 280.}, std::pair{.25, 290.}, std::pair{.4, 300.},  std::pair{.5, 310.},
                                 std::pair{.6, 320.},  std::pair{.7, 325.},  std::pair{.85, 340.}, std::pair{1., 350.}};
    constexpr int snapshots = 8 * targets.size();
    const auto frames = soft_core::liquid(snapshots);
    const auto sigma = soft_core::sigma;
    const auto cutoff = 2.5 * sigma;
    std::array<cpu::Evaluate, targets.size()> drivers;
    std::array<double, targets.size()> beta{};
    for (std::size_t k = 0; k < drivers.size(); ++k)
    {
        const auto [coupling, temperature] = targets[k];
        cpu::PairLJSoft term{.5, sigma, cutoff, .5, 2};
        term.set_lambda(coupling);
        drivers[k].set_units("real");
        drivers[k].set_neighbor(cpu::NeighborList<>{cutoff, .3 * sigma});
        drivers[k].set_evaluator(std::move(term));
        drivers[k].build();
        beta[k] = 1. / units::from_style("real").thermal_energy(temperature);
    }
    std::array<std::array<double, targets.size()>, snapshots> reduced{};
    auto sample = [&] {
        for (std::size_t i = 0; i < frames.size(); ++i)
        {
            for (std::size_t k = 0; k < drivers.size(); ++k)
            {
                auto frame = frames[i];
                drivers[k].run(frame);
                reduced[i][k] = frame.meta.get(kEnergy) * beta[k];
            }
        }
    };
    s.warmup(sample);
    s.measure(snapshots, "snapshot", sample);
    for (std::size_t i = 0; i < frames.size(); ++i)
    {
        for (std::size_t k = 0; k < drivers.size(); ++k)
        {
            s.metric("u_" + std::to_string(k) + "_" + std::to_string(i), reduced[i][k], "1");
        }
    }
    s.check_oracle("first", reduced.front().front(), -33391.99431532805, 0, 1e-8, "1",
                   "OpenMM 8.6.1.dev-b399af4 Reference CustomNonbondedForce, snapshot 0, lambda=0.15, U/(R*280 K)");
    s.check_oracle("snapshot_13", reduced[13].back(), -164030.10240064323, 0, 1e-8, "1",
                   "OpenMM 8.6.1.dev-b399af4 Reference CustomNonbondedForce, snapshot 13, lambda=1, U/(R*350 K)");
    s.check_oracle("last", reduced.back().back(), -164101.530022812, 0, 1e-8, "1",
                   "OpenMM 8.6.1.dev-b399af4 Reference CustomNonbondedForce, snapshot 63, lambda=1, U/(R*350 K)");
}
} // namespace
