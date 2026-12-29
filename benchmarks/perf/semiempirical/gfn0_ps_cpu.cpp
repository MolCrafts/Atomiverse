#include <cmath>
#include <numeric>

#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "gfn1_phosphorothioate.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn0-ps-cpu --size 192 --threads 1 --repeats 5 --json -
// MeO–[P(=S)(OMe)–O]192–Me (1545 atoms), singlet, 0 K, one AMD EPYC 9655 thread.
// Best of five alternating gradients after warm-up, Python GFN0.calc_forces 53.297873 s,
// xtb 6.8.0 singlepoint (accuracy 1) 69.044517 s. Native case best of five 45.462332 s.
ATV_PERF_CASE(s, {"semiempirical.gfn0-ps-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN0 forces on neutral phosphorothioate, size in repeat units",
                  {"phosphorothioate"},
                  0.03,
                  1e-5})
{
    auto frame = phosphorothioate(s.size(192));
    cpu::semiempirical::GFN0 method;
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    auto sum = [&](auto key) {
        auto col = frame.span(key);
        return std::accumulate(col.data(), col.data() + frame.nlocal(), 0.0);
    };
    s.check_invariant("net_charge", sum(kAtom_charge), 1e-9, "e", "neutral chain");
    s.check_invariant("net_force", std::hypot(sum(kAtom_fx), sum(kAtom_fy), sum(kAtom_fz)), 1e-8, "eV/A",
                      "translation invariance");
}
} // namespace
