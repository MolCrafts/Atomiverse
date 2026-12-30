/// @file benchmarks/perf/semiempirical/dftb3_kmesh_cpu.cpp
/// @brief Periodic 3ob forces on a displaced diamond supercell.
/// atv_perf run --case semiempirical.dftb3-kmesh-cpu --size 4 --threads 1 --warmup 0 --repeats 1
/// AMD EPYC 9655, 384 C, folded 3×1×1, SCC 1e-10, one thread each on the same core.
/// After one warm-up, best of five alternating calls was 29.5709 s native, 29.2085 s via Python calc_forces
/// and 57.8204 s for DFTB+ 26.1 (3ob-3-1, full third order, zero temperature).
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.dftb3-kmesh-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB3 diamond forces on a folded 3x1x1 mesh, --size is n for n x n x (n-1)",
                  {"forces"}})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    constexpr double basis[][3] = {{0, 0, 0},       {0, .5, .5},     {.5, 0, .5},     {.5, .5, 0},
                                   {.25, .25, .25}, {.25, .75, .75}, {.75, .25, .75}, {.75, .75, .25}};
    constexpr double lattice = 3.567;
    const int n = s.size(4);
    if (n < 2)
        throw std::invalid_argument("Use at least two repeats");
    const int nz = n - 1;
    cpu::Frame frame(8 * n * n * nz);
    const double side = n * lattice;
    frame.box = cpu::Box(Mat3::diagonal(side, side, nz * lattice));
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const int cell = a / 8;
        const int ix = cell / (n * nz);
        const double t = a + 1;
        const auto& r = basis[a % 8];
        frame.span(kAtom_atomic_number)[a] = 6;
        frame.span(kAtom_x)[a] = lattice * (ix + r[0]) + .012 * std::sin(.71 * t);
        frame.span(kAtom_y)[a] = lattice * (cell / nz % n + r[1]) + .014 * std::cos(.43 * t);
        frame.span(kAtom_z)[a] = lattice * (cell % nz + r[2]) + .011 * std::sin(.37 * t);
    }
    DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_k_points(ATV::electronic::KPointList{{{-1. / 3, 0, 0}, {0, 0, 0}}, {2., 1.}});
    method.set_convergence(1e-10);
    method.set_max_iter(200);
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    const auto q = frame.span(kAtom_charge);
    s.check_invariant("net_charge", std::accumulate(q.data(), q.data() + frame.nlocal(), 0.), 1e-7, "e",
                      "Neutral closed shell");
    double net = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto f = frame.span(key);
        net = std::hypot(net, std::accumulate(f.data(), f.data() + frame.nlocal(), 0.));
    }
    s.check_invariant("net_force", net, 1e-8, "eV/A", "Translation invariance");
}
} // namespace
