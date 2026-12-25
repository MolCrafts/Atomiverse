// Full public GFN0 energy + force calls on isolated water clusters.
#include <cmath>
#include <numeric>
#include <utility>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "nddo_water.h"

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn0-forces.cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN0 water clusters with a fresh or reused Evaluate driver",
                  {"fresh", "reuse"},
                  0.03,
                  1e-5}) {
    const int waters = s.size(16);
    const BigInt calls = s.steps(5);
    auto frame = nddo_water::water_cluster(waters);
    // Use the planar xTB pin for each monomer.
    for (int i = 2; i < frame.nlocal(); i += 3)
        frame.span(kAtom_z)[i] = frame.span(kAtom_z)[i - 2];

    auto setup = [](cpu::Evaluate& eval) {
        eval.set_units("metal");
        cpu::semiempirical::GFN0 method;
        method.with_forces = true;
        eval.on(evaluate::Phase::evaluate).add(std::move(method));
        eval.build();
    };
    const bool fresh = s.variant() == "fresh";
    cpu::Evaluate reused;
    if (!fresh)
        setup(reused);
    auto run = [&] {
        if (fresh) {
            cpu::Evaluate eval;
            setup(eval);
            eval.run(frame);
        } else {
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
    s.check_invariant("net_charge", sum(kAtom_charge), 1e-9, "e",
                      "neutral cluster");
    s.check_invariant("net_force",
                      std::hypot(sum(kAtom_fx), sum(kAtom_fy), sum(kAtom_fz)),
                      1e-8, "eV/A", "translation invariance");
    if (waters == 1) {
        constexpr auto pin = "xtb 6.8.0 h2o_gfn0_offeq_grad";
        s.check_oracle("energy", frame.meta.get(kEnergy),
                       -4.366816418333 * 27.211386245988, 1e-3, 0, "eV", pin);
        s.check_oracle("oxygen_charge", frame.span(kAtom_charge)[0],
                       -0.70179664, 1e-7, 0, "e", pin);
        s.check_oracle("oxygen_fx", frame.span(kAtom_fx)[0],
                       3.4755571770244e-4 * 27.211386245988 / 0.52917726, 1e-4,
                       0, "eV/A", pin);
    }
}
} // namespace
