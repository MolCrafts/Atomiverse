/// @file benchmarks/perf/semiempirical/dftb0_3ob_cpu.cpp
/// @brief Forces on an isolated urea cluster cut from a tetragonal crystal.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::semiempirical;

// 400 urea molecules (3200 atoms, 8000 orbitals), AMD EPYC 9655, one busy thread per program.
// Best of five alternating warm Python calls, calc_forces plus energy and charges 61.7139 s,
// DFTB+ 26.1 set_geometry, gradients, energy and charges 76.2457 s. Native best 61.9801 s.
// atv_perf run --case semiempirical.dftb0-3ob-cpu --variant urea --size 400 --threads 1 --steps 1
ATV_PERF_CASE(s, {"semiempirical.dftb0-3ob-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Non-SCC 3ob urea cluster forces, --size in molecules",
                  {"urea"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    constexpr int species[] = {6, 8, 7, 7, 1, 1, 1, 1};
    constexpr double motif[][3] = {{0, 0, .326},         {0, 0, .595},        {.145, .145, .175},
                                   {-.145, -.145, .175}, {.144, .144, -.039}, {-.144, -.144, -.039},
                                   {.257, .257, .282},   {-.257, -.257, .282}};
    const int molecules = s.size(400);
    const int n = static_cast<int>(std::ceil(std::cbrt(molecules / 2.)));
    cpu::Frame frame(8 * molecules);
    frame.box = cpu::Box::cubic(6. * n + 40.);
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
        frame.span(kAtom_x)[a] = 20. + 5.565 * u;
        frame.span(kAtom_y)[a] = 20. + 5.565 * v;
        frame.span(kAtom_z)[a] = 20. + 4.684 * w;
    }
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::ThreeOb);
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    const auto calls = s.steps(1);
    s.measure(calls, "call", [&] {
        for (ATV::BigInt i = 0; i < calls; ++i)
            call();
    });
    const auto q = method.last_charges();
    s.check_invariant("net_charge", std::accumulate(q.begin(), q.end(), 0.), 1e-7, "e",
                      "Neutral closed-shell urea cluster");
}
} // namespace
