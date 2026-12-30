// atv_perf run --case component.pair.tersoff-mod-cpu --threads 1 --repeats 1 --artifacts snapshots
// Kumagai et al., Comput. Mater. Sci. 39, 457 (2007). Compare with
// LAMMPS tersoff/mod run 0 pre yes post no, including the full neighbour rebuild.
// 50,653 Si at 0.055 atoms/angstrom^3, 0.3 angstrom skin. Exclude model
// loading and 200 steps of 2 fs at 2500 K. AMD EPYC 9655, one thread,
// best of five alternating calls against LAMMPS 2025.7.22.4.0 on the same
// snapshot. Native 0.133923 s vs 0.387721 s, Python Evaluate.run
// 0.156919 s vs 0.366871 s.
#include <cmath>
#include <numbers>

#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/temp_rescale.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/tersoff_modified.h"
#include "lj_liquid.h"
#include "snapshot.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

constexpr auto silicon = "Si Si Si 1 2.3890327 -.365 1 1 1.345797 121.00047 3.0 0.3 3.2300135 "
                         "3281.5905 .93810551 0.20173476 730418.72 1000000 1 26";

ATV_PERF_CASE(s, {"component.pair.tersoff-mod-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Modified Tersoff on liquid silicon",
                  {"periodic"}})
{
    const int side = s.size(37);
    if (side < 5 || side > 1290)
        throw UsageError("choose a lattice side in [5,1290]");
    auto frame = liquid::make_liquid(side, .055, false);
    const int n = frame.nlocal();
    const double scale = std::sqrt(5000 * liquid::kMass / (2 * liquid::kTemperature * 28.0855));
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 14;
        frame.span(kAtom_mass)[i] = 28.0855;
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
            frame.span(key)[i] *= scale;
    }
    cpu::TersoffModified term{silicon, {{14, "Si"}}};
    cpu::md::MD melt;
    melt.set_units("metal");
    melt.set_neighbor(cpu::NeighborList<>{term.neighbor_cutoff(), .3});
    melt.set_integrator(cpu::md::VelocityVerlet{.002});
    melt.set_evaluator(cpu::TersoffModified{silicon, {{14, "Si"}}});
    melt.set_thermostat(cpu::md::TempRescale{10, 2500, 2500, 0, .5});
    melt.build();
    atv_perf::advance(melt, frame, 200);

    // Loss of the initial simple cubic Bragg peak along each axis.
    const double box = std::cbrt(n / .055);
    const double wave = 2 * std::numbers::pi * side / box;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        double re = 0;
        double im = 0;
        for (int i = 0; i < n; ++i)
        {
            const double phase = frame.span(key)[i] * wave;
            re += std::cos(phase);
            im += std::sin(phase);
        }
        s.check_invariant(key.key, std::hypot(re, im) / n, 0.2, "1", "Loss of initial lattice order");
    }

    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{term.neighbor_cutoff(), .3});
    eval.set_evaluator(std::move(term));
    eval.build();
    Timer timer(s, eval, frame, 1);
    timer.warmup();
    timer.measure();
    s.artifact("snapshot.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    s.metric("box", box, "angstrom");
    const double energy = frame.meta.get(kEnergy);
    s.metric("atoms", n, "atoms");
    s.metric("potential", energy, "eV");
    s.check_invariant("pair energy", energy - frame.meta.get(kEnergyPair), 0, "eV", "Only pair forces are active");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "eV/angstrom", "Zero net force per atom");
    }
}
} // namespace
