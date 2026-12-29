/// @brief Four-site nanotube chains at liquid density (sigma/16 Å)^3 = 0.80.
// atv_perf run --case md.nanotube-stretch-cpu --size 36 --threads 1 --steps 100
// Same 46,656 sites through Python MD.run(frame, 100) and LAMMPS 22 Jul 2025 Update 4
// run 100 pre no post no after run 0, energy and virial every step. AMD EPYC 9655,
// one thread each, best of five alternating runs after warm-up: 0.4060 s and 1.0951 s.
#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_nanotube_stretch.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <cmath>
#include <utility>

namespace atv_perf
{
namespace
{
using namespace ATV;

ATV_PERF_CASE(s, {"md.nanotube-stretch-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Nanotube axial stretch with excluded intrachain LJ pairs",
                  {"liquid"}})
{
    const int side = s.size(36);
    if (side < 8 || side % 4 || side > 1288)
        throw UsageError("Nanotube stretch needs a multiple of four in [8,1288]");
    const int n = side * side * side;
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(16. * side);
    for (int i = 0; i < n; ++i)
    {
        const int x = i % side;
        const int y = i / side % side;
        const int z = i / side / side;
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 3000;
        frame.span(kAtom_x)[i] = 8 + 16 * x + .03 * (i % 7);
        frame.span(kAtom_y)[i] = 8 + 16 * y + .17 * (i % 5);
        frame.span(kAtom_z)[i] = 8 + 16 * z + .13 * (i % 11);
        frame.span(kAtom_vx)[i] = .7 * (2 * (x % 2) - 1);
        frame.span(kAtom_vy)[i] = .5 * (2 * (z % 2) - 1);
        frame.span(kAtom_vz)[i] = .3 * (2 * (y % 2) - 1);
    }
    frame.rebuild_tag_index(0, n);
    for (int i = 0; i < n; ++i)
    {
        if (i % 4 != 3)
            frame.add_bond(i, i + 1, i % 4);
    }
    frame.build_special_list();

    cpu::md::MD sim;
    sim.set_units("metal");
    if (s.threads() > 0)
        sim.set_threads(s.threads());
    sim.set_neighbor(cpu::NeighborList<>{37., 4.});
    sim.set_integrator(cpu::md::VelocityVerlet{.0005});
    sim.set_evaluator(cpu::BondNanotubeStretch({std::tuple{10, 10, 16.}, std::tuple{13, 4, 16.}, std::pair{32., 16.}}));
    cpu::PairLJCut lj(.06, 14.85, 37.);
    lj.set_energy_shift(false);
    lj.set_special_bonds(0, 0, 0);
    sim.set_evaluator(std::move(lj));
    sim.set_thermo(1, {"pe", "press"});
    sim.build();
    sim.run(frame, 0);
    if (side == 36)
    {
        s.check_oracle("initial_bond_energy", frame.meta.get(kEnergyBond), 5190.271671698545, 0., 1.e-8, "eV",
                       "LAMMPS 22 Jul 2025 Update 4, metal, mesocnt, run 0 ebond on these chains");
    }
    Timer timer(s, sim, frame, s.steps(100));
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "count");
    double residual = 0.;
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
    {
        double sum = 0.;
        const auto v = frame.span(key);
        for (int i = 0; i < n; ++i)
            sum += v[i];
        residual += sum * sum;
    }
    s.check_invariant("center_of_mass_speed", std::sqrt(residual) / n, 1.e-10, "Å/ps",
                      "Equal masses, zero initial momentum and internal forces only");
}
} // namespace
} // namespace atv_perf
