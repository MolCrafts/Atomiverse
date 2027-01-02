// Full public GFN0 energy + force calls on isolated water clusters.
#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <type_traits>
#include <utility>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "nddo_water.h"

namespace atv_perf
{
// Both backends: atv_perf run --case semiempirical.gfn0-forces-cpu --variant reuse --size 256
//      --steps 1 --threads 1 --warmup 1 --repeats 1
// With the same input and a reused driver, alternate one warm call per
// backend with libxtb 6.8.0 singlepoint (GFN0, accuracy 1, 0 K, one thread).
// Best of two on AMD EPYC 9655: CPU 1.24438 s, libxtb 1.99359 s,
// GeForce RTX 5090 0.337802 s. Check energy, charges and signed forces.
// For the complete CPU molecular list, use --size 96 with the same options.
// Two alternating pairs on an AMD EPYC 9965 took 0.1341 and 0.1347 s here
// and 0.2479 and 0.2485 s in libxtb 6.8.0, with one warm-up per call.
// Compare energy and the first oxygen charge and x force in the metrics.
template <class Driver, class Method, class List = ATV::cpu::NeighborList<>>
void gfn0_water(Session& s)
{
    using namespace ATV;
    const int waters = s.size(16);
    const BigInt calls = s.steps(5);
    auto frame = nddo_water::water_cluster(waters);
    // Use the planar xTB pin for each monomer.
    for (int i = 2; i < frame.nlocal(); i += 3)
        frame.span(kAtom_z)[i] = frame.span(kAtom_z)[i - 2];

    auto setup = [&](Driver& eval) {
        eval.set_units("metal");
        Method method;
        if constexpr (std::is_same_v<Driver, cpu::Evaluate>)
        {
            static_cast<cpu::Component&>(method).register_standalone_neighbors(eval, frame);
        }
        else
        {
            // Cover the full diagonal of the 4 x 4 water layers for EEQ.
            const int last_layer = (waters - 1) / 16;
            const double height = 4. * last_layer;
            eval.set_neighbor(List{std::max(22., std::hypot(13.2, 12.93, height) + .01), 0.3});
        }
        eval.on(evaluate::Phase::evaluate).add(std::move(method));
        eval.build();
    };
    const bool fresh = s.variant() == "fresh";
    Driver reused;
    if (!fresh)
        setup(reused);
    auto run = [&] {
        if (fresh)
        {
            Driver eval;
            setup(eval);
            eval.run(frame);
        }
        else
        {
            reused.run(frame);
        }
    };
    s.warmup(run);
    s.measure(static_cast<double>(calls), "call", [&] {
        for (BigInt i = 0; i < calls; ++i)
            run();
    });
    auto sum = [&](auto key) {
        auto col = frame.span(key);
        return std::accumulate(col.data(), col.data() + frame.nlocal(), 0.0);
    };
    s.metric("energy", frame.meta.get(kEnergy), "eV");
    s.metric("first_oxygen_charge", frame.span(kAtom_charge)[0], "e");
    s.metric("first_oxygen_fx", frame.span(kAtom_fx)[0], "eV/A");
    s.check_invariant("net_charge", sum(kAtom_charge), 1e-9, "e", "neutral cluster");
    s.check_invariant("net_force", std::hypot(sum(kAtom_fx), sum(kAtom_fy), sum(kAtom_fz)), 1e-8, "eV/A",
                      "translation invariance");
    if (waters == 1)
    {
        constexpr auto pin = "xtb 6.8.0 h2o_gfn0_offeq_grad";
        s.check_oracle("energy", frame.meta.get(kEnergy), -4.366816418333 * 27.211386245988, 1e-3, 0, "eV", pin);
        s.check_oracle("oxygen_charge", frame.span(kAtom_charge)[0], -0.70179664, 1e-7, 0, "e", pin);
        s.check_oracle("oxygen_fx", frame.span(kAtom_fx)[0], 3.4755571770244e-4 * 27.211386245988 / 0.52917726, 1e-4, 0,
                       "eV/A", pin);
    }
}
} // namespace atv_perf
