/// @brief Eight periodic snapshots per window at 12 evenly spaced soft-core couplings.
/// atv_perf run --case sampling.ti-window-records-cpu --variant lj --threads 1 --repeats 1
/// 50,653 atoms, reduced density 0.8, cutoff 2.5 sigma, skin 0.3 sigma.
/// Five warm runs alternating with OpenMM 8.6.1.dev-b399af4 CPU CustomNonbondedForce
/// (energy and lambda derivative), AMD EPYC 9655, one thread each. Best seconds for
/// native Evaluate / fully consumed Python ti_window_records / OpenMM, by --variant
/// lj 2.725552 / 2.707200 / 6.923195, coul 4.180528 / 4.139615 / 17.608889.
#include "../core/perf.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_coul_soft.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"sampling.ti-window-records-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Soft-core energy and coupling derivative at liquid density",
                  {"lj", "coul"}})
{
    constexpr int side = 37;
    constexpr int n = side * side * side;
    constexpr double spacing = 120.0 / side;
    const double sigma = spacing * std::cbrt(0.8);
    const double cutoff = 2.5 * sigma;
    constexpr int windows = 12;
    constexpr int per_window = 8;
    constexpr int snapshots = windows * per_window;
    std::vector<cpu::Frame> frames;
    frames.reserve(snapshots);
    for (int id = 0; id < snapshots; ++id)
    {
        auto& frame = frames.emplace_back(n);
        frame.box = cpu::Box::cubic(side * spacing);
        for (int i = 0; i < n; ++i)
        {
            frame.span(kAtom_tag)[i] = i;
            frame.span(kAtom_mass)[i] = 12;
            frame.span(kAtom_type)[i] = 0;
            frame.span(kAtom_charge)[i] = i == n - 1 ? 0 : (i % 2 ? .5 : -.5);
            // Reproducible jitter on a 1/2048 nm grid, exact in single precision.
            auto coordinate = [&](int axis, int cell) {
                auto h = static_cast<std::uint32_t>(i + 1 + n * (3 * id + axis)) * 2654435761U;
                h = (h ^ (h >> 16)) * 2246822519U;
                const double x = spacing * (cell + .5) + .15 * (h / 2147483648. - 1);
                return std::round(x * 204.8) / 204.8;
            };
            frame.span(kAtom_x)[i] = coordinate(0, i % side);
            frame.span(kAtom_y)[i] = coordinate(1, i / side % side);
            frame.span(kAtom_z)[i] = coordinate(2, i / side / side);
        }
    }

    auto measure = [&](auto pair, double reference) {
        cpu::Evaluate eval;
        eval.set_units("real");
        eval.set_neighbor(cpu::NeighborList<>{cutoff, .3 * sigma});
        eval.set_evaluator_ref(pair);
        eval.build();
        std::array<double, snapshots> energy{};
        std::array<double, snapshots> derivative{};
        auto sample = [&] {
            for (int window = 0; window < windows; ++window)
            {
                pair.set_lambda(static_cast<double>(window) / (windows - 1));
                for (int j = 0; j < per_window; ++j)
                {
                    const int i = window * per_window + j;
                    auto frame = frames[i];
                    eval.run(frame);
                    energy[i] = frame.meta.get(kEnergy);
                    derivative[i] = pair.dU_dlambda();
                }
            }
        };
        s.warmup(sample);
        s.measure(snapshots, "snapshot", sample);
        for (std::size_t i = 0; i < frames.size(); ++i)
        {
            const auto id = std::to_string(i);
            s.metric("energy_" + id, energy[i], "kcal/mol");
            s.metric("derivative_" + id, derivative[i], "kcal/mol");
        }
        double decoupled = 0;
        double hard_endpoint = 0;
        for (int j = 0; j < per_window; ++j)
        {
            decoupled += std::abs(energy[j]);
            const int i = snapshots - per_window + j;
            hard_endpoint += std::abs(derivative[i] - energy[i]);
        }
        s.check_invariant("decoupled", decoupled, 0, "kcal/mol", "At zero coupling the energy vanishes");
        s.check_invariant("hard_endpoint", hard_endpoint, 0, "kcal/mol",
                          "At unit coupling the softening slope vanishes for p = 2");
        s.check_oracle("interior_derivative", derivative[snapshots / 2], reference, 0, 1e-8, "kcal/mol",
                       "OpenMM 8.6.1.dev-b399af4 Reference, CustomNonbondedForce CutoffPeriodic, "
                       "alpha=0.5, p=2, lambda=6/11, snapshot 48, getEnergyParameterDerivatives");
    };
    if (s.variant() == "lj")
    {
        measure(cpu::PairLJSoft{.5, sigma, cutoff, .5, 2}, -110010.63853151831);
    }
    else
    {
        measure(cpu::PairCoulSoft{cutoff, sigma, .5, 2}, -833309.0839909383);
    }
}
} // namespace
