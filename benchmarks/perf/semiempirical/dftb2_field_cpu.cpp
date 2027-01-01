/// @file benchmarks/perf/semiempirical/dftb2_field_cpu.cpp
/// @brief Aligned water molecules on a cubic grid with 4 Å spacing in a static field.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <cmath>

namespace
{
using namespace atv_perf;

// Python DFTB2.calc_forces vs DFTB+ 26.1, mio-1-1, 0 K, SCC 1e-10 e from
// neutral atoms. Both used (0.02, -0.01, 0.02) V/Å at the Cartesian origin.
// Scale --size through 4, 6, 7 and 8. At 8 (512 waters, 3072 orbitals) the
// next cube projects above 120 s with cubic diagonalization cost.
// AMD EPYC 9754, one active thread each by CPU ticks, one-minute load 10-39.
// Best of five alternating pairs after warm-up: Python 91.8485 s, DFTB+ 26.1
// 107.5489 s. Each pair checked energy, atomic charges and signed forces.
// The native case defaults to 7 because a cold call at 8 exceeded 120 s.
ATV_PERF_CASE(s, {"semiempirical.dftb2-field-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Molecular mio SCC forces in a uniform electric field, --size n for n^3 waters",
                  {"evaluate"}})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(7);
    cpu::Frame frame(3 * n * n * n);
    frame.box = cpu::Box::cubic(4. * n + 30.);
    constexpr double water[][3] = {{0., 0., 0.}, {.757, 0., .586}, {-.742, .062, .612}};
    int a = 0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k < n; ++k)
            {
                for (const auto& r : water)
                {
                    frame.span(kAtom_atomic_number)[a] = a % 3 == 0 ? 8 : 1;
                    frame.span(kAtom_tag)[a] = a + 1;
                    frame.span(kAtom_x)[a] = 4. * i + r[0];
                    frame.span(kAtom_y)[a] = 4. * j + r[1];
                    frame.span(kAtom_z)[a] = 4. * k + r[2];
                    ++a;
                }
            }
        }
    }
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_electric_field({.02, -.01, .02});
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    double fx = 0.;
    double fy = 0.;
    double fz = 0.;
    for (int atom = 0; atom < a; ++atom)
    {
        fx += frame.span(kAtom_fx)[atom];
        fy += frame.span(kAtom_fy)[atom];
        fz += frame.span(kAtom_fz)[atom];
    }
    s.check_invariant("net_force", std::hypot(fx, fy, fz), 1e-8, "eV/Å",
                      "A uniform field leaves a neutral cluster force-free");
}
} // namespace
