#include <cmath>
#include <numeric>

#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "gfn1_phosphorothioate.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn0-ps-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN0 forces on neutral phosphorothioate, size in repeat units",
                  {"phosphorothioate"},
                  0.03,
                  1e-5})
{
    auto frame = phosphorothioate(s.size(208));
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
