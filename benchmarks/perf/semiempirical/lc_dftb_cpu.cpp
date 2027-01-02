/// @file benchmarks/perf/semiempirical/lc_dftb_cpu.cpp
/// @brief Planar all-trans H2N-(CH=CH)n-CN, 4n+5 atoms and 10n+14 orbitals.
/// atv_perf run --case semiempirical.lc-dftb-cpu --size 160 --threads 1
/// AMD EPYC 9754, GCC 15.2.0 Release, 645 atoms and 1614 orbitals. One CPU
/// per process, CPU/wall 0.996 to 1.000, sampled one-minute load 27 to 124.
/// After one warm-up each, alternate five fresh Python calc_energy calls
/// with DFTB+ 26.1 processes. Best wall times were 45.739 s and 67.489 s.
/// Both used OB2 1-1 base, 0 K, SCC 1e-10 e, no restart and full matrix
/// exchange. Give DFTB+ coordinates in Bohr (Angstrom times 1.8897261245650618)
/// to avoid the different Bohr radius used for GenFormat input. Each pair
/// checked total and exchange energies, frontier gap and atomic charges.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <cmath>
#include <numeric>
#include <stdexcept>

namespace
{
using namespace atv_perf;
void polyene(Session& s, bool forces)
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(forces ? 140 : 160);
    cpu::Frame frame(4 * n + 5);
    frame.box = cpu::Box::cubic(4. * n + 50.);
    int a = 0;
    auto append = [&](int z, double x, double y) {
        frame.span(kAtom_atomic_number)[a] = z;
        frame.span(kAtom_tag)[a] = a + 1;
        frame.span(kAtom_x)[a] = x;
        frame.span(kAtom_y)[a] = y;
        frame.span(kAtom_z)[a] = 0.;
        ++a;
    };
    append(7, -1.238416, .715);
    append(1, -2.1131, .21);
    append(1, -1.238416, 1.725);
    double x = 0.;
    double y = 0.;
    const double cosine = std::sqrt(0.75);
    for (int i = 0; i < 2 * n; ++i)
    {
        const int sign = i % 2 == 0 ? 1 : -1;
        append(6, x, y);
        append(1, x, y - sign * 1.09);
        const double length = sign == 1 ? 1.34 : 1.46;
        x += length * cosine;
        y += sign * length * 0.5;
    }
    append(6, x, y);
    append(7, x + cosine * 1.16, y - .58);
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster};
    model.set_range_separation(.3);
    model.set_convergence(1e-10);
    model.set_max_iter(250);
    auto run = [&] {
        if (forces)
        {
            model.calc_forces(frame);
        }
        else
        {
            model.calc_energy(frame);
        }
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", model.last_energy(), "eV");
    s.metric("exchange", model.last_e_exchange(), "eV");
    const auto gap = model.last_homo_lumo_gap();
    if (!gap)
        throw std::runtime_error("LC-DFTB polyene is missing a frontier orbital");
    s.metric("gap", *gap, "eV");
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    if (n == 160)
    {
        s.check_oracle("energy", model.last_energy(), -22253.42866330748, 1e-5, 0., "eV",
                       "DFTB+ 26.1 OB2 1-1 base, matrix LC, SCC 1e-10 e, coordinates in Bohr");
    }
    s.check_invariant("residual", model.last_scc_residual(), model.tol(), "e", "Maximum charge or density change");
    if (forces)
    {
        if (n == 140)
        {
            s.check_oracle("donor_fx", frame.span(kAtom_fx)[0], 1.17540070, 1e-4, 0., "eV/A",
                           "DFTB+ 26.1 OB2 1-1 base, matrix LC, SCC 1e-10 e, results.tag first nitrogen");
        }
        const auto sum = [&](auto key) {
            const auto values = frame.span(key);
            return std::accumulate(values.data(), values.data() + frame.nlocal(), 0.);
        };
        s.check_invariant("net_force", std::hypot(sum(kAtom_fx), sum(kAtom_fy), sum(kAtom_fz)), 1e-10, "eV/A",
                          "Translation invariance");
    }
}

ATV_PERF_CASE(s, {"semiempirical.lc-dftb-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Molecular OB2 base LC-DFTB energy",
                  {"evaluate"},
                  0.03,
                  1e-5})
{
    polyene(s, false);
}

// atv_perf run --case semiempirical.lc-dftb-forces-cpu --size 140 --threads 1
// 565 atoms, 1414 orbitals. DFTB+ 26.1 exceeded 120 s at 645, 725 and 805 atoms.
// AMD EPYC 9754, GCC 15.2.0 Release. One active thread each (CPU/wall
// 0.987 to 1.000), sampled one-minute load 29 to 50 during timed pairs.
// After one warm-up each, alternate DFTB+ 26.1 with CalculateForces = Yes
// and fresh Python calc_forces calls five times. Same OB2 base parameters,
// Bohr coordinates and SCC settings as the energy case above, 250 cycles
// maximum. Best times were 31.689 s for Atomiverse and 61.020 s for DFTB+.
// Each pair agreed within 1e-5 eV, 1e-5 e and 1e-4 eV/Angstrom per component.
ATV_PERF_CASE(s, {"semiempirical.lc-dftb-forces-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Molecular OB2 base LC-DFTB forces",
                  {"evaluate"},
                  0.03,
                  1e-5})
{
    polyene(s, true);
}
} // namespace
