/// @file benchmarks/perf/semiempirical/dftb2_3ob_lattice_cpu.cpp
/// @brief Formamide crystal at Γ. --size n repeats the six-atom motif n times along each lattice vector.
/// AMD EPYC 9655, 750 atoms, one thread, best of five alternating warm calls.
/// Energy, forces and stress at SCC 1e-11 and Ewald 1e-12 took 8.88553 s here and 25.5162 s in DFTB+ 26.1.
/// Native case: atv_perf run --case semiempirical.dftb2-3ob-lattice-cpu --size 5 --threads 1
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

namespace
{
using namespace atv_perf;
using namespace ATV;
using namespace ATV::cpu::semiempirical;

void formamide(cpu::Frame& frame, int n, DFTB2& model)
{
    Mat3 cell = Mat3::diagonal(5.17 * n, 5.26 * n, 4.19 * n);
    cell(0, 1) = .73 * n;
    cell(0, 2) = -.47 * n;
    cell(1, 2) = .61 * n;
    frame.box = cpu::Box(cell);
    constexpr int z[] = {6, 8, 7, 1, 1, 1};
    constexpr double xyz[][3] = {{0, 0, 0},         {1.21, .04, -.03}, {-.68, 1.17, .10},
                                 {-.55, -.93, .04}, {-.21, 2.02, .36}, {-1.67, 1.13, -.11}};
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const int copy = a / 6;
        const int i = copy / (n * n);
        const int j = copy / n % n;
        const int k = copy % n;
        frame.span(kAtom_atomic_number)[a] = z[a % 6];
        frame.span(kAtom_tag)[a] = a + 1;
        frame.span(kAtom_x)[a] = xyz[a % 6][0] + 2.2 + 5.17 * i + .73 * j - .47 * k;
        frame.span(kAtom_y)[a] = xyz[a % 6][1] + 1.7 + 5.26 * j + .61 * k;
        frame.span(kAtom_z)[a] = xyz[a % 6][2] + 1.8 + 4.19 * k;
    }
    model.set_convergence(1e-11);
    model.set_max_iter(300);
    model.set_ewald(12., 1e-12);
}

ATV_PERF_CASE(s, {"semiempirical.dftb2-3ob-lattice-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB2 3ob periodic formamide, energy, charges, forces and stress",
                  {"evaluate"},
                  0.03,
                  1e-5})
{
    const int n = s.size(5);
    cpu::Frame frame(6 * n * n * n);
    DFTB2 model{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    formamide(frame, n, model);
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{model.neighbor_cutoff(), .3});
    eval.on(evaluate::Phase::evaluate).add_ref(model);
    eval.build();
    auto run = [&] { eval.run(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", model.last_energy(), "eV");
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    s.check_invariant("charge_residual", model.last_scc_residual(), model.tol(), "e", "Maximum SCC residual");
}

/// Folded 3x1x1, neutral formamide, 0 K, SCC 1e-11 e and Ewald 1e-12.
/// With one AMD EPYC 9754 thread and 4x4x4 repeats (384 atoms, 960 orbitals),
/// the best of five alternating calls after warm-up took 8.76173 s for Python
/// calc_stress and 25.1964 s for DFTB+ 26.1 (3ob-3-1, ThirdOrderFull=No).
/// Both used one active thread (99-100% CPU). The 5x5x5 reference exceeded 120 s.
ATV_PERF_CASE(s, {"semiempirical.dftb2-3ob-kmesh-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB2 3ob formamide stress on a folded 3x1x1 mesh",
                  {"stress"}})
{
    const int n = s.size(4);
    cpu::Frame frame(6 * n * n * n);
    DFTB2 model{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    formamide(frame, n, model);
    model.set_k_points({.mesh = {3, 1, 1}});
    auto run = [&] { model.calc_stress(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", model.last_energy(), "eV");
    s.metric("stress_xy", model.last_stress()[3], "eV/A^3");
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    s.check_invariant("charge_residual", model.last_scc_residual(), model.tol(), "e", "Maximum SCC residual");
}
} // namespace
