/// @file benchmarks/perf/semiempirical/dftb_d3_triclinic_cpu.cpp
/// @brief Gamma-point mio urea in a skew cell, forces with pair or pair plus ATM dispersion.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <numeric>

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::semiempirical;

// 4x4x4 urea (1024 atoms), mio-1-1, 22 Bohr. AMD EPYC 9655, one busy thread each.
// Best of five alternating warm Python calc_forces and DFTB+ 26.1 runs.
// BJ 40.4434 s vs 65.8705 s, BJ plus ATM 47.1990 s vs 84.6549 s (native 38.9549 s).
// atv_perf run --case semiempirical.dftb-d3-triclinic-cpu --variant pair|atm --size 4 --threads 1 --steps 1
ATV_PERF_CASE(s, {"semiempirical.dftb-d3-triclinic-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Skew urea crystal forces, --size in unit cells per edge",
                  {"pair", "atm"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    // Two CO(NH2)2 molecules per tetragonal cell, related by a quarter turn
    // and z inversion. Apply a homogeneous shear to the entire crystal.
    constexpr int species[] = {6, 8, 7, 7, 1, 1, 1, 1};
    constexpr double motif[][3] = {{0, 0, .326},         {0, 0, .595},        {.145, .145, .175},
                                   {-.145, -.145, .175}, {.144, .144, -.039}, {-.144, -.144, -.039},
                                   {.257, .257, .282},   {-.257, -.257, .282}};
    const int n = s.size(4);
    auto cell = Mat3::diagonal(5.565, 5.565, 4.684);
    cell(0, 1) = .17;
    cell(0, 2) = -.09;
    cell(1, 2) = .13;
    cpu::Frame frame(16 * n * n * n);
    frame.box.set_cell(cell * n);
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const int copy = a / 16;
        const int i = copy / (n * n);
        const auto& [x, y, z] = motif[a % 8];
        const bool second = a % 16 >= 8;
        const double u = i + (second ? .5 - y : x);
        const double v = copy / n % n + (second ? x : .5 + y);
        const double w = copy % n + (second ? -z : z);
        frame.span(kAtom_atomic_number)[a] = species[a % 8];
        frame.span(kAtom_tag)[a] = a + 1;
        frame.span(kAtom_x)[a] = cell(0, 0) * u + cell(0, 1) * v + cell(0, 2) * w;
        frame.span(kAtom_y)[a] = cell(1, 1) * v + cell(1, 2) * w;
        frame.span(kAtom_z)[a] = cell(2, 2) * w;
    }
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::lattice);
    method.set_convergence(1e-10);
    method.set_max_iter(200);
    method.set_mixing(.3);
    method.set_ewald(10., 1e-11);
    method.set_dispersion(
        DftbD3{.periodic = true, .three_body = s.variant() == "atm", .cutoff = 22 * ATV::units::kBohrInAngstrom});
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    const auto calls = s.steps(1);
    s.measure(calls, "call", [&] {
        for (ATV::BigInt i = 0; i < calls; ++i)
            call();
    });
    const auto q = method.last_charges();
    s.check_invariant("net_charge", std::accumulate(q.begin(), q.end(), 0.), 1e-7, "e",
                      "Neutral closed-shell urea cell");
}
} // namespace
