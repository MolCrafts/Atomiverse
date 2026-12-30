#include <cmath>
#include <numeric>

#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "nddo_water.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn2-field-cpu --size 448 --threads 1
// Distorted waters on a 4 Å grid, F = (0.001, 0, 0) a.u. Compare with
// tblite 0.8.0 GFN2-xTB singlepoint, 0 K, accuracy 0.0005, max-iter 250.
// AMD EPYC 9655, one thread, best of five alternating calls after warm-up
// on 448 waters (1344 atoms). Atomiverse 31.0326 s, tblite 39.9361 s.
ATV_PERF_CASE(s, {"semiempirical.gfn2-field-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 forces in a uniform electric field, size in waters",
                  {"water"},
                  0.03,
                  1e-5})
{
    auto frame = nddo_water::water_cluster(s.size(448));
    const BigInt calls = s.steps(1);
    cpu::semiempirical::GFN2 method;
    method.set_electric_field({0.001, 0, 0});
    method.set_max_iter(250);
    method.set_convergence(1e-8);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(static_cast<double>(calls), "call", [&] {
        for (BigInt i = 0; i < calls; ++i)
            run();
    });
    auto sum = [&](auto key) {
        auto col = frame.span(key);
        return std::accumulate(col.data(), col.data() + frame.nlocal(), 0.0);
    };
    s.check_invariant("net_charge", sum(kAtom_charge), 1e-9, "e", "neutral water cluster");
    s.check_invariant("net_force", std::hypot(sum(kAtom_fx), sum(kAtom_fy), sum(kAtom_fz)), 1e-8, "eV/A",
                      "a uniform field exerts zero net force on a neutral molecule");
}
} // namespace
