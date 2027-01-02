/// @file benchmarks/perf/semiempirical/dftb2_ps_cpu.cpp
/// @brief Extended (Cys-phosphoserine)n peptide with neutral termini and protonated phosphate.
/// Coordinates in Angstrom. For DFTB+ 26.1 use Bohr (multiply by 1.8897261245650618),
/// mio-1-1 v1.1.0, H=s, C/N/O=p, P/S=d, SCC at 0 K, mixing 0.3, tolerance 1e-10 e,
/// CalculateForces and WriteResultsTag. See MIO.md for data attribution.
///
/// At --size 32 the chain has 867 atoms and 2726 orbitals. Scaling in
/// four-repeat increments projected 145 s for the next size (120 s limit).
/// AMD EPYC 9754, GCC 15.2.0 Release FP64, one active thread per program
/// verified by CPU time and affinity. One-minute load samples ranged from
/// 38 to 73 during measurement. After one warm pair, the best of five
/// alternating Python DFTB2.calc_forces calls and DFTB+ 26.1 processes
/// took 85.335 s and 96.281 s respectively. Each pair started from neutral
/// atoms and checked energy, all atomic charges and signed force components
/// within 1e-5 eV, 1e-5 e and 1e-4 eV/Angstrom.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

namespace
{
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.dftb2-ps-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Molecular mio forces on a sulfur-containing phosphopeptide",
                  {"phosphopeptide"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    struct Atom
    {
        int number;
        double x, y, z;
    };
    constexpr Atom repeat[] = {
        {7, 0.0, 0.0, 0.0},      {1, 0.05, -1.0, 0.02},   {6, 1.22, 0.78, 0.0},    {1, 1.14, 1.38, -0.9},
        {6, 1.09, 1.72, 1.2},    {1, 0.12, 2.21, 1.15},   {1, 1.13, 1.1, 2.1},     {16, 2.39, 2.96, 1.24},
        {1, 2.12, 3.47, 2.46},   {6, 2.55, 0.06, 0.08},   {8, 2.62, -1.16, 0.2},   {7, 3.64, 0.82, -0.02},
        {1, 3.7, 1.82, -0.03},   {6, 4.86, 0.04, 0.03},   {1, 4.79, -0.56, 0.93},  {6, 4.73, -0.9, -1.17},
        {1, 3.76, -1.39, -1.12}, {1, 4.77, -0.28, -2.07}, {8, 5.77, -1.87, -1.22}, {15, 5.69, -2.95, -2.4},
        {8, 6.75, -3.98, -2.24}, {8, 4.24, -3.61, -2.32}, {1, 4.18, -4.28, -3.01}, {8, 5.89, -2.13, -3.78},
        {1, 6.81, -1.79, -3.84}, {6, 6.19, 0.76, -0.05},  {8, 6.26, 1.98, -0.17},
    };
    constexpr int count = std::size(repeat);
    const int n = s.size(32);
    constexpr double pitch = 7.28;
    cpu::Frame frame(count * n + 3);
    frame.box = cpu::Box::cubic(25.79 + pitch * n);
    auto atom = [&](int i, const Atom& a, double offset) {
        frame.span(kAtom_atomic_number)[i] = a.number;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = a.x + offset;
        frame.span(kAtom_y)[i] = a.y;
        frame.span(kAtom_z)[i] = a.z;
    };
    for (int copy = 0; copy < n; ++copy)
    {
        for (int i = 0; i < count; ++i)
            atom(copy * count + i, repeat[i], pitch * copy);
    }
    atom(count * n, {1, -.86, .54, .02}, 0.);
    atom(count * n + 1, {8, 0., 0., 0.}, pitch * n);
    atom(count * n + 2, {1, .79, .57, .01}, pitch * n);
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.check_invariant("charge_residual", method.last_scc_residual(), method.tol(), "e", "Maximum SCC residual");
}
} // namespace
