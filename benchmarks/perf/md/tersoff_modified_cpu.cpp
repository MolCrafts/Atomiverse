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

void measure_liquid(Session& s, const char* table, int z, const char* label, double mass, double density,
                    double temperature, double dt)
{
    const int side = s.size(37);
    if (side < 5 || side > 1290)
        throw UsageError("choose a lattice side in [5,1290]");
    auto frame = liquid::make_liquid(side, density, false);
    const int n = frame.nlocal();
    const double scale = std::sqrt(temperature * liquid::kMass / (liquid::kTemperature * mass));
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = z;
        frame.span(kAtom_mass)[i] = mass;
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
            frame.span(key)[i] *= scale;
    }
    cpu::TersoffModified term{table, {{z, label}}};
    cpu::md::MD melt;
    melt.set_units("metal");
    melt.set_neighbor(cpu::NeighborList<>{term.neighbor_cutoff(), .3});
    melt.set_integrator(cpu::md::VelocityVerlet{dt});
    melt.set_evaluator(cpu::TersoffModified{table, {{z, label}}});
    melt.set_thermostat(cpu::md::TempRescale{10, temperature, temperature, 0, .5});
    melt.build();
    atv_perf::advance(melt, frame, 200);

    // Loss of the initial simple cubic Bragg peak along each axis.
    const double box = std::cbrt(n / density);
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

ATV_PERF_CASE(s, {"component.pair.tersoff-mod-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Modified Tersoff on liquid silicon",
                  {"periodic"}})
{
    measure_liquid(s, silicon, 14, "Si", 28.0855, .055, 2500, .002);
}

// atv_perf run --case component.pair.tersoff-mod-c-cpu --threads 1 --repeats 1 --artifacts snapshots
// 50,653 C at 0.11 atoms/angstrom^3, cutoff 2.10 angstrom, skin 0.30. Exclude loading and
// 200 melt steps of 0.5 fs at 6000 K. Rebuild neighbours on each warmed evaluation.
// AMD EPYC 9655, one thread, best of five alternating calls on the same snapshot with
// LAMMPS 2025.7.22.4.0 tersoff/mod/c run 0 pre yes post no. Native 0.0319948 s vs
// 0.0646374 s, Python Evaluate.run 0.0747410 s vs 0.100965 s.
ATV_PERF_CASE(s, {"component.pair.tersoff-mod-c-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Modified Tersoff with a repulsive offset on liquid carbon",
                  {"periodic"}})
{
    constexpr auto carbon = "C C C 3 0.8 -0.57058 0.72751 1 2.2119 346.7 1.95 0.15 3.4879 1393.6 "
                            "0.72751 1.5724e-7 12.04 18.908 0.2 6 -0.35";
    measure_liquid(s, carbon, 6, "C", 12.011, .11, 6000, .0005);
}
} // namespace
