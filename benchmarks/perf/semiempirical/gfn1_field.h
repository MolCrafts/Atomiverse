#pragma once

#include "../polyglycine_geometry.h"

#include <cmath>
#include <numeric>

namespace atv_perf
{
template <class Method>
void gfn1_field(Session& s)
{
    using namespace ATV;
    auto frame = polyglycine::geometry(s.size(136), false);
    Method method;
    method.set_electric_field({0., 0.001, 0.});
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.check_invariant("shell_residual", method.last_scc_residual(), method.tol(), "e", "Maximum shell SCC residual");
    auto sum = [&](auto key) {
        auto col = frame.span(key);
        return std::accumulate(col.data(), col.data() + frame.nlocal(), 0.);
    };
    s.check_invariant("net_force", std::hypot(sum(kAtom_fx), sum(kAtom_fy), sum(kAtom_fz)), 1e-8, "eV/A",
                      "Uniform field on a neutral chain");
}
} // namespace atv_perf
