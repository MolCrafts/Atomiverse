/// @file benchmarks/perf/semiempirical/dftb3_d3_cpu.cpp
/// @brief Stacked uracil, alternating orientation and 3.36 Å layer spacing.
/// atv_perf run --case semiempirical.dftb3-d3-cpu --size 76 --threads 1 --warmup 0 --repeats 1
/// AMD EPYC 9754, 76 uracils (912 atoms), one active thread each. Neutral 3ob-3-1,
/// full third order, hydrogen exponent 4, SCC 1e-10 e, BJ and ATM cutoffs 22 Bohr.
/// After one warm-up pair, the best of five alternating wall times was 64.9968 s
/// for Python DFTB3.calc_forces(frame) and 105.7126 s for DFTB+ 26.1 including
/// input and results.tag output. Each pair checked energy, charges and all forces.
/// The native case above took 75.019 s in a separate single-call check.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.dftb3-d3-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "3ob DFTB3-D3(BJ) forces including ATM, --size counts uracils",
                  {"forces"}})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int layers = s.size(76);
    if (layers < 2)
        throw std::invalid_argument("A stack needs at least two uracils");
    cpu::Frame frame(12 * layers);
    constexpr int species[]{7, 6, 7, 6, 6, 6, 8, 8, 1, 1, 1, 1};
    constexpr double xy[][2]{{1.36, 0},    {.69, 1.20},  {-.68, 1.19}, {-1.4, .01},   {-.64, -1.22},  {.70, -1.17},
                             {1.30, 2.25}, {-2.62, .03}, {2.37, .02},  {-1.17, 2.08}, {-1.21, -2.15}, {1.28, -2.08}};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int layer = i / 12;
        const int odd = layer % 2;
        frame.span(kAtom_atomic_number)[i] = species[i % 12];
        frame.span(kAtom_x)[i] = 3.5 + .55 * odd + (1 - 2 * odd) * xy[i % 12][0];
        frame.span(kAtom_y)[i] = 3. + .25 * odd + (1 - 2 * odd) * xy[i % 12][1];
        frame.span(kAtom_z)[i] = 1.42 + 3.36 * layer;
    }
    DFTB3 method(DftbSkSet::ThreeOb);
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_dispersion(DftbD3{false, true, 22 * units::kBohrInAngstrom});
    method.set_convergence(1e-10);
    method.set_max_iter(200);
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    const auto q = frame.span(kAtom_charge);
    s.check_invariant("net_charge", std::accumulate(q.data(), q.data() + frame.nlocal(), 0.), 1e-7, "e",
                      "Neutral stack");
    double net = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto f = frame.span(key);
        net = std::hypot(net, std::accumulate(f.data(), f.data() + frame.nlocal(), 0.));
    }
    s.check_invariant("net_force", net, 1e-8, "eV/A", "Translation invariance");
}
} // namespace
