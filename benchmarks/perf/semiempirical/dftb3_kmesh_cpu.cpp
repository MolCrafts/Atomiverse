/// @file benchmarks/perf/semiempirical/dftb3_kmesh_cpu.cpp
/// @brief Periodic 3ob forces and stress on a displaced diamond supercell.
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
using namespace ATV;
using namespace ATV::cpu::semiempirical;

void diamond(cpu::Frame& frame, int nx, int ny, int nz, DFTB3& method)
{
    constexpr double basis[][3] = {{0, 0, 0},       {0, .5, .5},     {.5, 0, .5},     {.5, .5, 0},
                                   {.25, .25, .25}, {.25, .75, .75}, {.75, .25, .75}, {.75, .75, .25}};
    constexpr double lattice = 3.567;
    frame.box = cpu::Box(Mat3::diagonal(nx * lattice, ny * lattice, nz * lattice));
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const int cell = a / 8;
        const int ix = cell / (ny * nz);
        const double t = a + 1;
        const auto& r = basis[a % 8];
        frame.span(kAtom_atomic_number)[a] = 6;
        frame.span(kAtom_x)[a] = lattice * (ix + r[0]) + .012 * std::sin(.71 * t);
        frame.span(kAtom_y)[a] = lattice * (cell / nz % ny + r[1]) + .014 * std::cos(.43 * t);
        frame.span(kAtom_z)[a] = lattice * (cell % nz + r[2]) + .011 * std::sin(.37 * t);
    }
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_convergence(1e-10);
    method.set_max_iter(200);
}

ATV_PERF_CASE(s, {"semiempirical.dftb3-kmesh-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB3 diamond forces on a folded 3x1x1 mesh, --size is n for n x n x (n-1)",
                  {"forces"}})
{
    const int n = s.size(4);
    if (n < 2)
        throw std::invalid_argument("Use at least two repeats");
    cpu::Frame frame(8 * n * n * (n - 1));
    DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    diamond(frame, n, n, n - 1, method);
    method.set_k_points(ATV::electronic::KPointList{{{-1. / 3, 0, 0}, {0, 0, 0}}, {2., 1.}});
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

/// Folded 2x2x2, 3ob-3-1, full third order, DampXH exponent 4, 0 K, SCC 1e-10 e, Ewald 1e-13.
/// At --size 4 (4x3x3, 288 carbon atoms, 1152 orbitals) on an AMD EPYC 9754,
/// the best of five alternating calls after one warm-up each was 73.0803 s for Python
/// calc_stress and 102.7135 s for DFTB+ 26.1 including startup and results.tag.
/// Each used one thread (99.99% and 98.89% CPU). Stress agreed within 4.91e-9 eV/Å³.
/// The next 4x4x3 supercell exceeded 120 s in DFTB+ 26.1.
ATV_PERF_CASE(s, {"semiempirical.dftb3-k-stress-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB3 diamond stress on a folded 2x2x2 mesh, --size is n for n x (n-1) x (n-1)",
                  {"stress"}})
{
    const int n = s.size(4);
    if (n < 2)
        throw std::invalid_argument("Use at least two repeats");
    cpu::Frame frame(8 * n * (n - 1) * (n - 1));
    DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    diamond(frame, n, n - 1, n - 1, method);
    method.set_k_points(ATV::electronic::MonkhorstPack{{2, 2, 2}});
    std::array<double, 6> stress{};
    auto call = [&] { stress = method.calc_stress(frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.metric("stress_xy", stress[3], "eV/A^3");
    double error = 0.;
    for (std::size_t i = 0; i < stress.size(); ++i)
        error = std::hypot(error, stress[i] - frame.meta.get(kStress)[i] / frame.box.volume());
    s.check_invariant("virial", error, 1e-12, "eV/A^3", "Extensive virial divided by volume");
    s.check_invariant("charge_residual", method.last_scc_residual(), method.tol(), "e", "Maximum SCC residual");
}

/// AMD EPYC 9965, 96 C (--size 3), 3ob-3-1, full third order, Fermi width k_B T
/// in Ha at 10000 K, SCC 1e-10 e, Ewald 1e-13, folded 3x1x1. One thread each.
/// After one warm-up, best of five alternating calls was 0.9712 s for Python
/// calc_stress on the prepared frame and 2.5491 s for DFTB+ 26.1 including
/// startup, PrintForces and results.tag (CPU/wall 100% and 83% respectively).
/// Stress agreed within 4.81e-9 eV/Å³. Native median was 0.9668 s per call.
ATV_PERF_CASE(s, {"semiempirical.dftb3-periodic-fermi-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB3 diamond stress at 10000 K on a folded 3x1x1 mesh, --size is n for n x (n-1) x (n-1)",
                  {"stress"}})
{
    const int n = s.size(3);
    if (n < 2)
        throw std::invalid_argument("Use at least two repeats");
    cpu::Frame frame(8 * n * (n - 1) * (n - 1));
    DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::lattice, 10000.};
    diamond(frame, n, n - 1, n - 1, method);
    method.set_k_points(ATV::electronic::MonkhorstPack{{3, 1, 1}});
    std::array<double, 6> stress{};
    auto call = [&] { stress = method.calc_stress(frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("free_energy", method.last_energy(), "eV");
    s.metric("entropy", method.last_entropy(), "k_B");
    s.metric("stress_xy", stress[3], "eV/A^3");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.check_invariant("electron_count", std::abs(method.last_electron_count() - 4. * frame.nlocal()), 1e-9, "e",
                      "Four valence electrons per carbon");
    s.check_invariant("charge_residual", method.last_scc_residual(), method.tol(), "e", "Maximum SCC residual");
}
} // namespace
