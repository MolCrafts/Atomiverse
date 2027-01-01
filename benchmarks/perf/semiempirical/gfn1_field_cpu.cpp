#include "../polyglycine_geometry.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace ATV;
using namespace atv_perf;

// H-(Gly)n-OH at 0 K in a transverse field of 0.001 atomic units.
ATV_PERF_CASE(s, {"semiempirical.gfn1-field-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN1 analytic forces in a static field on polyglycine, size in residues",
                  {"peptide"},
                  0.03,
                  1e-5})
{
    auto frame = polyglycine::geometry(s.size(136), false);
    cpu::semiempirical::GFN1 method;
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
} // namespace
