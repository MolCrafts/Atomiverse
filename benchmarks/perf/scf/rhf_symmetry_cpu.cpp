/// @file benchmarks/perf/scf/rhf_symmetry_cpu.cpp
/// @brief Fresh D2h RHF on linear acenes with a fixed B1u population.
#include "../core/perf.h"
#include "atomiverse/cpu/scf/rhf.h"
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using namespace atv_perf;

// Regular fused rings, C-C 1.40 Å and outward C-H 1.08 Å.
// Neutral singlet, exact Cartesian 6-31G, MINAO and CDIIS from cycle 1.
// atv_perf run --case scf.rhf-symmetry-cpu --size 5 --param b1u=6 --threads 1 --repeats 1
// Pentacene (36 atoms), AMD EPYC 9655, one thread, best of five alternating samples after warm-up.
// Native 19.4042 s, Python calc_energy 20.4153 s, PySCF 2.15.1 RHF.kernel 44.1984 s.
// Both use 4000 MB, 1e-11 Ha energy and 1e-8 Ha residual thresholds, no shift or damping.
ATV_PERF_CASE(
    s, {"scf.rhf-symmetry-cpu", Backend::cpu, Scope::warm_e2e, "Constrained closed-shell acene energy", {"acene"}})
{
    const int rings = s.size(5);
    const double requested = s.param_number("b1u", 6);
    if (rings < 2 || requested < 0 || requested > 26. * rings + 16 || std::fmod(requested, 2) != 0)
    {
        throw UsageError("Use at least two fused rings and an even B1u population");
    }
    const int count = static_cast<int>(requested);
    cpu::Frame frame(6 * rings + 6);
    frame.box = cpu::Box::cubic(1000.);
    int atom = 0;
    auto add = [&](int z, double x, double y) {
        frame.span(kAtom_atomic_number)[atom] = z;
        frame.span(kAtom_x)[atom] = x;
        frame.span(kAtom_y)[atom] = y;
        frame.span(kAtom_z)[atom] = 0;
        ++atom;
    };
    for (int i = 0; i <= 2 * rings; ++i)
    {
        const double x = .7 * std::numbers::sqrt3 * (i - rings);
        for (int sign : {1, -1})
        {
            const double y = .7 * (1 + i % 2) * sign;
            add(6, x, y);
            if (i % 2)
            {
                add(1, x, y + sign * 1.08);
            }
            else if (i == 0 || i == 2 * rings)
            {
                add(1, x + std::copysign(.54 * std::numbers::sqrt3, x), y + sign * .54);
            }
        }
    }
    double energy = 0;
    double residual = 0;
    int cycles = 0;
    auto run = [&] {
        RHF h{BasisSet::Pople631G, 0, 1e-11, 200};
        h.set_symmetry("D2h", {{"B1u", count}});
        h.set_diis(8, 1);
        h.set_convergence(1e-11, 1e-8);
        h.set_max_memory_mb(4000);
        if (s.threads() > 0)
        {
            h.set_threads(s.threads());
        }
        h.calc_energy(frame);
        if (!h.converged() || h.irrep_populations().at("B1u") != count)
        {
            throw std::runtime_error("Constrained RHF failed");
        }
        cycles = h.iterations();
        energy = h.energy();
        residual = h.diis_error();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    if (rings == 5 && count == 6)
    {
        s.check_oracle("energy", energy, -840.9538186449136, 1e-8, 0., "Ha",
                       "PySCF 2.15.1 D2h pentacene 6-31G RHF, ground-state B1u=6, kernel()");
    }
    s.metric("energy", energy, "Ha");
    s.metric("cycles", cycles, "count");
    s.check_invariant("residual", residual, 1e-8, "Ha", "Orthonormal density commutator");
}
} // namespace
