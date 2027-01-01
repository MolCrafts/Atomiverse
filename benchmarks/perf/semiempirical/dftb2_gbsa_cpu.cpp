/// @file benchmarks/perf/semiempirical/dftb2_gbsa_cpu.cpp
/// @brief Molecular SCC forces on H-(Gly)n-OH with one water per residue.
/// atv_perf run --case semiempirical.dftb2-gbsa-cpu --size 80 --threads 1
/// AMD EPYC 9754, 80 residues and 80 waters (803 atoms), mio-1-1 at 0 K.
/// One warm-up then five alternating fresh solves at SCC 1e-10 e. Best Python
/// calc_forces 45.106 s, DFTB+ 26.1 executable 53.780 s (1.19x). One active
/// thread each by CPU/wall time, one-minute load 46.8 to 66.9. The reference
/// exceeded 120 s at 92 residues. Input preparation precedes both timers.
/// Still, OBC-II with unity descreening and no offset, 1200 Bohr cutoff
/// covering the molecule, SASA with 302 points and zero area tolerance.
/// SurfaceTension 2.05817166406476 in units of 1e-5 Ha/Bohr² gives 0.002 eV/Å².
/// Maximum differences were 1.19e-7 eV, 6.58e-10 e and 1.22e-7 eV/Å per component.
#include "../polyglycine_geometry.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include <algorithm>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.dftb2-gbsa-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Hydrated polyglycine with a generalized Born solvent",
                  {"evaluate"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(80);
    const auto chain = polyglycine::geometry(n, false);
    cpu::Frame frame(chain.nlocal() + 3 * n);
    frame.box = chain.box;
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
        std::copy_n(chain.span(key).data(), chain.nlocal(), frame.span(key).data());
    std::copy_n(chain.span(kAtom_atomic_number).data(), chain.nlocal(), frame.span(kAtom_atomic_number).data());
    int a = chain.nlocal();
    auto place = [&](int z, double x, double y, double height) {
        frame.span(kAtom_atomic_number)[a] = z;
        frame.span(kAtom_x)[a] = x;
        frame.span(kAtom_y)[a] = y;
        frame.span(kAtom_z)[a] = height;
        ++a;
    };
    for (int r = 0; r < n; ++r)
    {
        const double x = 3.61 * r + 2.50;
        const double y = .70 * (r % 2);
        const double sign = r % 2 ? -1. : 1.;
        place(8, x, y - 4.12 * sign, 0.);
        place(1, x - .11, y - 3.17 * sign, .04);
        place(1, x + .91, y - 4.42 * sign, -.04);
    }
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    method.set_solvation(GBSA{78.4, {{1, 1.2}, {6, 1.7}, {7, 1.55}, {8, 1.52}}, .002, 1.4, .3});
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("electrostatic", method.last_e_gb(), "eV");
    s.metric("surface", method.last_e_surface(), "eV");
    s.check_invariant("scc_residual", method.last_scc_residual(), method.tol(), "e", "Maximum SCC charge change");
}
} // namespace
