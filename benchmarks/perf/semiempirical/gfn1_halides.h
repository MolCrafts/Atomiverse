#pragma once

#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_perf
{
// atv_perf run --case semiempirical.gfn1-cuda --variant halides --size 24 --threads 1
// Use semiempirical.gfn1-cpu for the host. 120 atoms, 504 orbitals, maximum
// shell residual 2e-9 e, 500 iterations at most. Median of five calls after
// one warm-up: 0.236 s on one AMD EPYC 9655 thread and 0.107 s on a GeForce
// RTX 5090. Best of five at accuracy 1e-4, one thread: 0.2779 s for xtb
// 6.8.0 and 0.3656 s for tblite 0.8.0.
//
// Clusters of chlorofluoromethane at 300 K. The C-Cl bonds in adjacent
// columns point in opposite directions. Distances are in Angstrom.
template <class Method>
void gfn1_halides(Session& s)
{
    using namespace ATV;
    const int copies = s.size(24);
    cpu::Frame frame(5 * copies);
    const int layers = copies / 12;
    frame.box = cpu::Box::cubic(60. + 12. * layers);
    constexpr int z[] = {6, 17, 9, 1, 1};
    constexpr double xyz[][3] = {{0, 0, 0}, {.07, -.05, 1.82}, {1.3, .05, -.46}, {-.52, .9, -.33}, {-.49, -.88, -.4}};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int copy = i / 5;
        const int row = copy / 4 % 3;
        const int layer = copy / 12;
        const auto& r = xyz[i % 5];
        frame.span(kAtom_atomic_number)[i] = z[i % 5];
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = r[0] + 4.7 * (copy % 4);
        frame.span(kAtom_y)[i] = r[1] + 4.9 * row;
        frame.span(kAtom_z)[i] = (copy % 2 ? -r[2] : r[2]) + 5.8 * layer;
    }
    Method model{0, 1, 300};
    model.set_convergence(2e-9);
    model.set_max_iter(500);
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    s.check_invariant("shell_residual", model.last_scc_residual(), model.tol(), "e", "Maximum shell SCC residual");
    if (copies == 24)
    {
        s.check_oracle("free_energy", model.last_energy(), -301.887631666250 * units::kHartreeInEv, 1e-4, 0., "eV",
                       "xtb 6.8.0 --gfn 1 --grad --json --etemp 300 --acc 0.0001 --iterations 500 --norestart");
    }
}
} // namespace atv_perf
