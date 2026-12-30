/// @file benchmarks/perf/semiempirical/dftb2_onsite_cpu.cpp
/// @brief All-trans OHC–(CH=CH)n–CHO with explicit H, 4n+6 atoms and 10n+18 orbitals.
/// atv_perf run --case semiempirical.dftb2-onsite-cpu --size 270 --threads 1
/// AMD EPYC 9655, 1086 atoms, 2718 orbitals, one busy thread each, load average 124–215.
/// Energy, charges and forces, mio-1-1 at 0 K, SCC 1e-11 e, no restart. Best of five
/// alternating calls after warm-up: native 42.413 s, Python 48.273 s, DFTB+ 26.1 70.668 s.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include <cmath>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.dftb2-onsite-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Molecular mio on-site SCC energy, charges and forces",
                  {"evaluate"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(270);
    cpu::Frame frame(4 * n + 6);
    frame.box = cpu::Box(Mat3::diagonal(4. * n + 50., 50., 50.));
    int a = 0;
    auto append = [&](int z, double x, double y) {
        frame.span(kAtom_atomic_number)[a] = z;
        frame.span(kAtom_tag)[a] = a + 1;
        frame.span(kAtom_x)[a] = x;
        frame.span(kAtom_y)[a] = y;
        frame.span(kAtom_z)[a] = 0.;
        ++a;
    };
    double x = 0.;
    double y = 0.;
    const double cosine = std::sqrt(0.75);
    for (int i = 0; i < 2 * n + 2; ++i)
    {
        const int sign = i % 2 == 0 ? 1 : -1;
        append(6, x, y);
        append(1, x, y - sign * 1.09);
        if (i == 0 || i == 2 * n + 1)
            append(8, x - sign * 1.22 * cosine, y + sign * 0.61);
        const double length = sign == 1 ? 1.46 : 1.34;
        x += length * cosine;
        y += sign * length * 0.5;
    }
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster};
    model.set_convergence(1e-11);
    model.set_max_iter(300);
    model.set_onsite_correction(
        std::vector<DftbOnsiteIntegral>{{1, {0}, {0}},
                                        {6, {0, .04973, .04973, -.01203}, {0, .10512, .10512, .02643}},
                                        {8, {0, .08672, .08672, -.00523}, {0, .14969, .14969, .03834}}});
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", model.last_energy(), "eV");
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    s.check_invariant("block_residual", model.last_scc_residual(), model.tol(), "e",
                      "Maximum SCC charge or entry change");
}
} // namespace
