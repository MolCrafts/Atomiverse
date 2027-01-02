/// @file benchmarks/perf/semiempirical/gfn2_periodic_fermi_cpu.cpp
/// @brief Gamma-point GFN2 free energy and forces for distorted graphene.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include <cmath>
#include <numbers>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn2-periodic-fermi-cpu --size 3 --threads 1
// 18 C atoms, 3000 K, 1e-9 e SCC threshold (accuracy 5e-5), damping 0.4, 250 cycles.
// AMD EPYC 9965, one active thread. After one warm-up pair, two alternating
// Python calls on fresh inputs took 0.157734 and 0.158434 s for calc_forces,
// 0.262422 and 0.262314 s for tblite 0.8.0 singlepoint.
// Multiples of three fold the two Dirac points onto Gamma before distortion.
ATV_PERF_CASE(s, {"semiempirical.gfn2-periodic-fermi-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 forces on graphene at 3000 K, size in primitive cells along each in-plane axis",
                  {"graphene"}})
{
    const int n = s.size(3);
    constexpr double a = 2.46;
    constexpr double height = a * std::numbers::sqrt3 / 2;
    auto cell = Mat3::diagonal(n * a, n * height, 14.);
    cell(0, 1) = -n * a / 2;
    cpu::Frame frame(2 * n * n);
    frame.box = cpu::Box(cell);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int row = i / (2 * n);
        const int column = i / 2 % n;
        const double u = row + .17 + (i % 2) / 3.;
        const double v = column + .17 + 2. * (i % 2) / 3.;
        frame.span(kAtom_atomic_number)[i] = 6;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = a * (u - v / 2) + .01 * std::sin(.65 * (i + 1));
        frame.span(kAtom_y)[i] = height * v + .01 * std::sin(1.23 * (i + 1));
        frame.span(kAtom_z)[i] = 7. + .03 * std::sin(1.75 * (i + 1));
    }
    GFN2 method{0, 1, DftbBoundary::lattice, 0., 3000.};
    method.set_max_iter(250);
    method.set_convergence(1e-9);
    const auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("entropy", method.last_entropy(), "k_B");
    if (n == 3)
    {
        s.check_oracle("free_energy", method.last_energy(), -1052.108632753722, 1e-4, 0., "eV",
                       "tblite 0.8.0, GFN2-xTB energy");
        s.check_oracle("carbon_fx", frame.span(kAtom_fx)[0], -0.418970715719, 1e-3, 0., "eV/A",
                       "tblite 0.8.0, negative x gradient on the first carbon");
    }
    s.check_invariant("electron_count", std::abs(method.last_electron_count() - 4. * frame.nlocal()), 1e-9, "e",
                      "Four valence electrons per carbon");
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "Maximum shell and multipole residual");
}
} // namespace
