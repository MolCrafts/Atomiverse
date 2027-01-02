#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn1-br-i-cpu --size 13 --threads 1
// 13 CH2BrI molecules, 300 K. Best of five alternating fresh gradients
// after warm-up on one AMD EPYC 9965 thread. Python calc_forces took
// 0.130841 s, xtb 6.8.0 singlepoint 0.147984 s and tblite 0.8.0 singlepoint
// 0.192778 s. Accuracy 0.0001 gives a 2e-9 e RMS charge threshold in
// both references. Here the same limit applies to the largest shell residual.
// Deviations from either reference stayed below 1e-8 eV, 1e-8 e and 3e-8 eV/Angstrom.
ATV_PERF_CASE(s, {"semiempirical.gfn1-br-i-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN1 analytic forces on an isolated cluster of bromoiodomethane molecules",
                  {"bromoiodomethane"}})
{
    const int molecules = s.size(13);
    constexpr int numbers[] = {6, 53, 35, 1, 1};
    constexpr double xyz[][3] = {
        {0, 0, 0}, {.07, -.05, 2.15}, {1.83, .02, -.66}, {-.52, .90, -.33}, {-.49, -.88, -.40}};
    cpu::Frame frame(5 * molecules);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int m = i / 5;
        const int row = m / 4;
        frame.span(kAtom_atomic_number)[i] = numbers[i % 5];
        frame.span(kAtom_x)[i] = xyz[i % 5][0] + 6.1 * (m % 4);
        frame.span(kAtom_y)[i] = xyz[i % 5][1] + 5.6 * row;
        frame.span(kAtom_z)[i] = xyz[i % 5][2];
    }
    cpu::semiempirical::GFN1 method{0, 1, 300};
    method.set_convergence(2e-9);
    method.set_max_iter(500);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    if (molecules == 13)
    {
        s.check_oracle("free_energy", method.last_energy(), -3891.942832504807, 1e-4, 0., "eV",
                       "xtb 6.8.0 GFN1, 300 K, accuracy 0.0001, 13 CH2BrI molecules");
    }
    s.check_invariant("shell_residual", method.last_scc_residual(), method.tol(), "e", "Maximum shell SCC residual");
}
} // namespace
