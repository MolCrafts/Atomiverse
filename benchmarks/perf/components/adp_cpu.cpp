/// @brief Binary alloy at 0.060 atoms per cubic angstrom, with a perturbed fcc start.
// atv_perf run --case component.adp-cpu --param table=AlCu.adp --threads 1 --steps 10
// 48,668 atoms, 1 fs Verlet, 0.3 angstrom skin, energy and virial every step.
// AMD EPYC 9655, best of five alternating samples after ten warm steps, one thread.
// ADP component 0.875637 s, LAMMPS 22 Jul 2025 update 4 pair_style adp (Pair) 1.3025 s.
// Same CPU, thread, skin and potential, 48,000 molten Al80Cu20 atoms at 1511 K and 0.060 atoms per cubic angstrom.
// Best of five alternating warm calls including list construction, Python Evaluate.run(frame) 0.158160 s,
// LAMMPS 22 Jul 2025 update 4 run 0 with energy and pressure tensor 0.201663 s.
#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/adp.h"
#include <cmath>
#include <fstream>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(
    s, {"component.adp-cpu", Backend::cpu, Scope::kernel, "Angular-dependent Al-Cu alloy in metal units", {"periodic"}})
{
    std::ifstream input(s.param("table", ""));
    if (!input)
        throw UsageError("supply --param table=PATH pointing to AlCu.adp");
    std::ostringstream text;
    text << input.rdbuf();
    cpu::ADP potential(text.str(), {{13, "Al"}, {29, "Cu"}});
    const int side = s.size(23);
    if (side < 4 || side > 800)
        throw UsageError("choose a lattice side in [4,800]");
    const int n = 4 * side * side * side;
    const double spacing = std::cbrt(4 / .060);
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(side * spacing);
    constexpr double basis[4][3] = {{0, 0, 0}, {0, .5, .5}, {.5, 0, .5}, {.5, .5, 0}};
    constexpr std::array position{kAtom_x, kAtom_y, kAtom_z};
    constexpr std::array velocity{kAtom_vx, kAtom_vy, kAtom_vz};
    for (int i = 0; i < n; ++i)
    {
        const bool copper = (static_cast<std::uint32_t>(i) * 2654435761U) % 5 == 0;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = copper ? 1 : 0;
        frame.span(kAtom_atomic_number)[i] = copper ? 29 : 13;
        frame.span(kAtom_mass)[i] = copper ? 63.546 : 26.982;
        int cell = i / 4;
        for (int k = 0; k < 3; ++k)
        {
            const double index = 3. * i + k + 1;
            frame.span(position[k])[i] =
                spacing * (cell % side + basis[i % 4][k] + .25) + .14 * std::sin(93.71 * index);
            frame.span(velocity[k])[i] = 5 * std::sin(7.731 * index);
            cell /= side;
        }
    }
    cpu::md::MD md;
    md.set_units("metal");
    md.set_neighbor(cpu::NeighborList<>{potential.neighbor_cutoff(), .3});
    md.set_evaluator_ref(potential);
    md.set_integrator(cpu::md::VelocityVerlet{.001});
    md.build();
    md.run(frame, 0);
    Timer timer(s, md, potential, frame, s.steps(10));
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "atoms");
    s.metric("potential", frame.meta.get(kEnergy), "eV");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "eV/angstrom", "Zero net force per atom");
    }
}
} // namespace
