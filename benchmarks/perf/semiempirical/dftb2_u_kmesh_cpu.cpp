/// @file benchmarks/perf/semiempirical/dftb2_u_kmesh_cpu.cpp
/// @brief Atomic +U forces on distorted diamond with inequivalent carbon sites.
// atv_perf run --case semiempirical.dftb2-u-kmesh-cpu --size 2 --threads 1 --steps 1 --warmup 0 --repeats 1
// Compare Python calc_forces with the corrected DFTB+ 26.1 mio-1-1 energy
// at the original geometry and both displacements (1e-4 A) per coordinate.
// Apply the same equal-filling formula to results.tag gross_atomic_charges.
// 32 C, folded 3x1x1, SCC 1e-10 e, Ewald 1e-11, U_C = 4 eV, 0 K.
// AMD EPYC 9754, one core, best of five alternating pairs after a warm pair.
// Python calc_forces 27.8536 s, DFTB+ 26.1 CLI 60.8138 s including startup
// and results.tag for each of 193 energies. CPU/wall at those times was 1.00 and 0.79.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <array>
#include <cmath>
#include <numeric>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.dftb2-u-kmesh-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB2 +U diamond forces, folded 3x1x1 mesh, --size n for 1 x 2 x n cells",
                  {"forces"}})
{
    constexpr double basis[][3] = {{0, 0, 0},       {0, .5, .5},     {.5, 0, .5},     {.5, .5, 0},
                                   {.25, .25, .25}, {.25, .75, .75}, {.75, .25, .75}, {.75, .75, .25}};
    constexpr double a = 3.567;
    const int n = s.size(2);
    cpu::Frame frame(16 * n);
    frame.box = cpu::Box::orthorhombic(a, 2 * a, n * a);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const auto& r = basis[i % 8];
        const int cell = i / 8;
        const int iy = cell / n;
        const double t = i + 1;
        frame.span(kAtom_atomic_number)[i] = 6;
        frame.span(kAtom_x)[i] = a * r[0] + .032 * std::sin(.71 * t);
        frame.span(kAtom_y)[i] = a * (iy + r[1]) + .034 * std::cos(.43 * t);
        frame.span(kAtom_z)[i] = a * (cell % n + r[2]) + .031 * std::sin(.37 * t);
    }

    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::lattice};
    method.set_k_points({.mesh = {3, 1, 1}});
    std::array<double, 96> u{};
    u[6] = 4.;
    method.set_spin({}, false, u);
    method.set_convergence(1e-10);
    method.set_max_iter(200);
    method.set_ewald(12., 1e-11);
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("hubbard", method.last_e_u(), "eV");
    const auto charges = method.last_charges();
    s.check_invariant("net_charge", std::accumulate(charges.begin(), charges.end(), 0.), 1e-7, "e",
                      "Four electrons per site on average");
    // For carbon, n = 4 - q and N = 8. Each site contributes U(1 - q^2/16).
    const double q2 = std::inner_product(charges.begin(), charges.end(), charges.begin(), 0.);
    s.check_invariant("hubbard_energy", method.last_e_u() - u[6] * (frame.nlocal() - q2 / 16.), 1e-5, "eV",
                      "Equal filling on the weighted atomic charges");
    double net = 0.;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto f = frame.span(key);
        net = std::hypot(net, std::accumulate(f.data(), f.data() + frame.nlocal(), 0.));
    }
    s.check_invariant("net_force", net, 1e-4, "eV/A", "Translation invariance within the force difference error");
}
} // namespace
