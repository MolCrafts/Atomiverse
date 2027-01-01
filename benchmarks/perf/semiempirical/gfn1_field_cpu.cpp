#include "../polyglycine_geometry.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn1-field-cpu --size 136 --threads 1
// H-(Gly)136-OH (955 atoms), 0 K, F = (0, 0.001, 0) atomic units, 250 iterations maximum.
// Python calc_forces at 1e-8 e maximum shell residual versus tblite 0.8.0 GFN1-xTB
// singlepoint and gradient at accuracy 5e-4 (1e-8 e RMS). Fresh solves after warm-up.
// Best of five alternating pairs on one AMD EPYC 9754 thread (over 99% CPU load each)
// gave 66.1486 s for Atomiverse and 102.4709 s for tblite. The field-induced energy
// shifts agreed within 3e-9 eV, charges within 3e-8 e and each force within 3e-7 eV/Angstrom.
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
