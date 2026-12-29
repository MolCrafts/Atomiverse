/// @brief Four-state configurational reduced potentials, 2, 3, 4 and 5 source snapshots.
/// atv_perf run --case sampling.mbar-reduced-cpu --threads 1 --repeats 5
/// AMD EPYC 9655, 50,653 atoms at reduced density 0.8, cutoff 2.5 sigma, skin 0.3 sigma.
/// Best of five warm runs on one thread. Python reduced_potentials (1.318032 s)
/// alternated with OpenMM 8.6.1.dev-b399af4 CPU CustomNonbondedForce (2.295128 s).
/// Native Evaluate with the same 56 reductions took 1.966617 s.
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
                  "Reduced potentials for four soft-core target states at liquid density",
                  {"lj"}})
{
    constexpr std::array coupling{.15, .4, .7, 1.};
    constexpr std::array temperature{280., 300., 325., 350.};
    constexpr int snapshots = 2 + 3 + 4 + 5;
    const auto frames = soft_core::liquid(snapshots);
    const auto sigma = soft_core::sigma;
    const auto cutoff = 2.5 * sigma;
    std::array<cpu::Evaluate, coupling.size()> drivers;
    std::array<double, coupling.size()> beta{};
    for (std::size_t k = 0; k < drivers.size(); ++k)
    {
        cpu::PairLJSoft term{.5, sigma, cutoff, .5, 2};
        term.set_lambda(coupling[k]);
        drivers[k].set_units("real");
        drivers[k].set_neighbor(cpu::NeighborList<>{cutoff, .3 * sigma});
        drivers[k].set_evaluator(std::move(term));
        drivers[k].build();
        beta[k] = 1. / units::from_style("real").thermal_energy(temperature[k]);
    }
    std::array<std::array<double, coupling.size()>, snapshots> reduced{};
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
    s.check_oracle("last", reduced.back().back(), -164030.10240064323, 0, 1e-8, "1",
                   "OpenMM 8.6.1.dev-b399af4 Reference CustomNonbondedForce, snapshot 13, lambda=1, U/(R*350 K)");
}
} // namespace
