#include <cmath>
#include <limits>

#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/ipea.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.ipea-open-shell-cpu --size 160 --threads 1
// xtb 6.8.0 --gfn 1 --vparam param_ipea-xtb.txt --etemp 300 --acc 0.01
// --iterations 250 --norestart --parallel 1. Doublet --grad and singlet --sp for Q = +1, -1.
// C321H323 (644 atoms), AMD EPYC 9655, one thread each, best of five alternating
// calls after warm-up. Python IPEA.calc_forces 42.8957 s, atv_perf 46.5707 s, xtb 63.6297 s.
ATV_PERF_CASE(s, {"semiempirical.ipea-open-shell-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "IPEA forces and both vertical gaps for a polyenyl doublet (size in C=C units)",
                  {"polyenyl"},
                  0.03,
                  1e-5})
{
    // •CH2-(CH=CH)n-H, a planar zigzag with equal 1.40 Å C-C bonds.
    const int repeats = s.size(160);
    if (repeats < 1 || repeats > (std::numeric_limits<int>::max() - 4) / 4)
        throw UsageError("polyenyl size must be positive and fit the Frame");
    const int carbons = 2 * repeats + 1;
    cpu::Frame frame(2 * carbons + 2);
    frame.box = cpu::Box::cubic(4. * carbons);
    const auto atom = [&](int i, int z, double x, double y) {
        frame.span(kAtom_atomic_number)[i] = z;
        frame.span(kAtom_x)[i] = x;
        frame.span(kAtom_y)[i] = y;
        frame.span(kAtom_z)[i] = 0.;
    };
    const double dx = std::sqrt(0.75);
    for (int i = 0; i < carbons; ++i)
    {
        const double x = 1.40 * dx * i;
        const double y = 0.70 * (i % 2);
        atom(2 * i, 6, x, y);
        atom(2 * i + 1, 1, x, y + (i % 2 ? 1.08 : -1.08));
    }
    atom(2 * carbons, 1, -1.08 * dx, 0.54);
    atom(2 * carbons + 1, 1, 1.40 * dx * (carbons - 1) + 1.08 * dx, 0.54);

    cpu::semiempirical::IPEA method(0, 2);
    method.set_convergence(2e-7);
    method.set_compute_vip(true);
    method.set_compute_vea(true);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1., "call", run);
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "shell population residual");
    s.metric("energy", method.last_energy(), "eV");
    s.metric("vip", method.last_vip(), "eV");
    s.metric("vea", method.last_vea(), "eV");
}
} // namespace
