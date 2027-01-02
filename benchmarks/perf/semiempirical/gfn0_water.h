// Full public GFN0 energy + force calls on isolated water clusters.
#pragma once
#include <cmath>
#include <numeric>
#include <type_traits>
#include <utility>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "nddo_water.h"

namespace atv_perf
{
// CPU: atv_perf run --case semiempirical.gfn0-forces-cpu --variant reuse --size 256
//      --steps 1 --threads 1 --warmup 1 --repeats 1
// Alternate five times with libxtb 6.8.0 singlepoint (GFN0, accuracy 1,
// 0 K, one thread). Hardware and best times are in benchmarks/results.csv.
template <class Driver, class Method>
void gfn0_water(Session& s)
{
    using namespace ATV;
    const int waters = s.size(16);
    const BigInt calls = s.steps(5);
    auto frame = nddo_water::water_cluster(waters);
    // Use the planar xTB pin for each monomer.
    for (int i = 2; i < frame.nlocal(); i += 3)
        frame.span(kAtom_z)[i] = frame.span(kAtom_z)[i - 2];

    auto setup = [](Driver& eval) {
        eval.set_units("metal");
        if constexpr (std::is_same_v<Driver, cpu::Evaluate>)
            eval.set_neighbor(cpu::NeighborList<>{22., 0.3});
        Method method;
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
