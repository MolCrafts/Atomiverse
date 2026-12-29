/// @brief Seven independent snapshots at four soft-core couplings.
#include "../core/perf.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_coul_soft.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"

#include <array>
#include <cmath>
#include <cstdint>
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
    constexpr std::array ids{3, 8, 1, 4, 7, 9, 2};
    constexpr std::array coupling{0., 0., .17, .68, .68, .68, 1.};
    std::vector<cpu::Frame> frames;
    frames.reserve(ids.size());
    for (int id : ids)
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
                auto h = static_cast<std::uint32_t>(i + 1 + 3 * id + 7 * axis) * 2654435761U;
                h = (h ^ (h >> 16)) * 2246822519U;
                const double x = spacing * (cell + .5) + .15 * (h / 2147483648. - 1);
                return std::round(x * 204.8) / 204.8;
            };
            frame.span(kAtom_x)[i] = coordinate(0, i % side);
            frame.span(kAtom_y)[i] = coordinate(1, i / side % side);
            frame.span(kAtom_z)[i] = coordinate(2, i / side / side);
        }
    }

    auto measure = [&](auto pair) {
        cpu::Evaluate eval;
        eval.set_units("real");
        eval.set_neighbor(cpu::NeighborList<>{cutoff, .3 * sigma});
        eval.set_evaluator_ref(pair);
        eval.build();
        std::array<double, ids.size()> energy{}, derivative{};
        auto sample = [&] {
            for (std::size_t i = 0; i < frames.size(); ++i)
            {
                if (i == 0 || coupling[i] != coupling[i - 1])
                    pair.set_lambda(coupling[i]);
                auto frame = frames[i];
                eval.run(frame);
                energy[i] = frame.meta.get(kEnergy);
                derivative[i] = pair.dU_dlambda();
            }
        };
        s.warmup(sample);
        s.measure(ids.size(), "snapshot", sample);
        for (std::size_t i = 0; i < frames.size(); ++i)
        {
            const auto id = std::to_string(ids[i]);
            s.metric("energy_" + id, energy[i], "kcal/mol");
            s.metric("derivative_" + id, derivative[i], "kcal/mol");
        }
        s.check_invariant("decoupled", std::abs(energy[0]) + std::abs(energy[1]), 0, "kcal/mol",
                          "At zero coupling the energy vanishes");
        s.check_invariant("hard_endpoint", derivative.back() - energy.back(), 0, "kcal/mol",
                          "At unit coupling the softening slope vanishes for p = 2");
    };
    if (s.variant() == "lj")
        measure(cpu::PairLJSoft{.5, sigma, cutoff, .5, 2});
    else
        measure(cpu::PairCoulSoft{cutoff, sigma, .5, 2});
}
} // namespace
