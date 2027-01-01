/// @file benchmarks/perf/semiempirical/gfn2_periodic_cpu.cpp
/// @brief Gamma-point forces on proton-ordered ice Ic.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn2-periodic-cpu --size 3 --threads 1
// Zero temperature, neutral singlet, mixing 0.4, 250 iterations,
// maximum SCC residual 1e-9, tblite accuracy 5e-5.
// 648 atoms, 1296 orbitals, AMD EPYC 9754. One warm-up and five alternating
// Python calls per program on fresh inputs. Best calc_forces 24.391907 s,
// tblite 0.8.0 singlepoint 91.220133 s. One active thread each by CPU ticks,
// one-minute system load 29.6 to 79.1. The next cube exceeded 120 s in tblite.
ATV_PERF_CASE(s, {"semiempirical.gfn2-periodic-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Distorted ice Ic forces, --size in conventional cells per edge",
                  {"ice"},
                  0.03,
                  1e-5})
{
    const int n = s.size(3);
    const auto cell = Mat3::diagonal(6.38, 6.39, 6.36);
    cpu::Frame frame(24 * n * n * n);
    frame.box = cpu::Box(cell * n);
    // Diamond oxygen sublattices. Each donates along the two bonds
    // with positive x. Displace every site to remove space-group symmetry.
    const Vec3 sites[] = {{0, 0, 0}, {0, .5, .5}, {.5, 0, .5}, {.5, .5, 0}};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int copy = i / 24;
        const int layer = copy / n / n;
        const Vec3 origin{static_cast<double>(layer), static_cast<double>(copy / n % n), static_cast<double>(copy % n)};
        const int sub = i / 3 % 2;
        const double offset = .17 + .25 * sub;
        const auto oxygen = cell * (origin + sites[i / 6 % 4] + Vec3{offset, offset, offset});
        const int bond = i % 3 == 2 ? -1 : i % 3;
        const int a = i + 1;
        frame.span(kAtom_tag)[i] = a;
        frame.span(kAtom_atomic_number)[i] = bond == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = oxygen[0] + .547 * std::abs(bond) + .018 * std::sin(.65 * a);
        frame.span(kAtom_y)[i] = oxygen[1] + .57 * bond + .018 * std::sin(1.23 * a);
        frame.span(kAtom_z)[i] = oxygen[2] + .562 * bond * (1 - 2 * sub) + .018 * std::sin(1.75 * a);
    }
    GFN2 method(0, 1, DftbBoundary::lattice);
    method.set_max_iter(250);
    method.set_convergence(1e-9);
    const auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    const auto charges = method.last_charges();
    s.check_invariant("net_charge", std::accumulate(charges.begin(), charges.end(), 0.), 1e-7, "e", "Neutral cell");
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "Largest shell or multipole residual");
    if (n == 3)
    {
        s.check_oracle("energy", method.last_energy(), -29874.504178557094, 1e-4, 0., "eV", "tblite 0.8.0, GFN2-xTB");
        s.check_oracle("oxygen_fx", frame.span(kAtom_fx)[0], -.58439669, 1e-3, 0., "eV/A",
                       "tblite 0.8.0, first oxygen, negative x gradient");
    }
}
} // namespace
