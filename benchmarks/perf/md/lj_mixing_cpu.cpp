/// @brief Single-point forces and NVE steps of a binary liquid with mixed LJ sizes and cutoffs.
// atv_perf run --case md.lj-mixing-cpu --variant sixthpower --size 36 --steps 100 --threads 1
// Use md.lj-mixing-long-cpu for charges ±0.25 and ik PPPM (order 5, 64³, alpha 0.9).
// Repeat with --warmup 1 --repeats 1 --artifacts snapshots for five alternating trials.
// The snapshot gives both Python drivers identical starting positions and velocities.
// Alternate MD.run and LAMMPS 22 Jul 2025 Update 4 run 100 pre no post no after 100 warm-up
// steps. Use lj/cut or lj/cut/coul/long 2.75, pair_modify shift yes, table 12 tabinner 0.75 for long,
// neighbor skin 0.3, fix nve, dt 0.002 and thermo pe press every step.
// AMD EPYC 9655, one thread, 46,656 atoms at density 0.8. Best times in seconds
// (native, Python MD.run, LAMMPS) were (1.11980, 1.09916, 2.49422) for LJ
// and (3.49002, 3.81360, 8.81894) for LJ with screened Coulomb and PPPM.
//
// Single points at density 0.8 on AMD EPYC 9655 with the same cutoffs, skin and PPPM mesh.
// atv_perf run --case md.lj-mixing-evaluate-cpu --variant sixthpower --size 62 --threads 1
// atv_perf run --case md.lj-mixing-long-evaluate-cpu --variant sixthpower --size 44 --threads 1
// Use the snapshot procedure above. Run five trials, alternating warmed native calls,
// Python Evaluate.run(frame) and LAMMPS 22 Jul 2025 Update 4 run 0 pre yes post no.
// Each call includes pair and neighbor setup.
// One busy thread each, one-minute load 127–178. Best seconds (native, Python, LAMMPS)
// were (0.153392, 0.161274, 0.216793) for 238,328 atoms with LJ
// and (0.123363, 0.146742, 0.198600) for 85,184 atoms with PPPM and table 12.
// For force accuracy replay the charged case with analytic erfc and full-precision 4π
// as in python/tests/test_pppm.py (0.5 Coulomb cutoff plus Lepton to 2.75, alpha 0.9).

#include "../components/host.h"
#ifdef ATV_HAS_EVALUATE
#include "atomiverse/cpu/evaluate/evaluate.h"
#endif
#include "atomiverse/cpu/longrange/pppm.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"

#include <concepts>
#include <iomanip>
#include <ostream>

namespace atv_perf
{
namespace
{
using namespace ATV;

template <class Driver>
void mixed_liquid(Session& s, bool charged)
{
    auto frame = component::liquid(s.size(36));
    const int n = frame.nlocal();
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_type)[i] = 1 + i % 2;
        frame.span(kAtom_charge)[i] = charged ? (i % 2 == 0 ? 0.25 : -0.25) : 0;
    }
    s.artifact("initial", [&](std::ostream& out) {
        out << std::setprecision(17);
        for (int i = 0; i < n; ++i)
        {
            for (const auto& key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
                out << frame.span(key)[i] << ' ';
            out << '\n';
        }
    });
    const auto mix = s.variant() == "geometric" ? LJCutMix::geometric : LJCutMix::sixthpower;
    const std::vector<LJTypeCoeff> rows{{1, 1, 0.8, 0.95, 2.5}, {2, 2, 1.2, 1.05, 2.75}};
    Driver driver;
    constexpr bool dynamics = std::same_as<Driver, cpu::md::MD>;
    driver.set_units("lj");
    if (s.threads() > 0)
        driver.set_threads(s.threads());
    if constexpr (dynamics)
        driver.set_integrator(cpu::md::VelocityVerlet{component::kLiquid.dt});
    driver.set_neighbor(cpu::NeighborList<>{2.75, component::kSkin});
    if (charged)
    {
        driver.set_evaluator(cpu::PairLJCutCoulLong{rows, 0.9, 2.75, mix});
        driver.set_evaluator(cpu::KSpacePPPM{0.9, {64, 64, 64}, 5});
    }
    else
    {
        driver.set_evaluator(cpu::PairLJCut{rows, 2.75, mix});
    }
    if constexpr (dynamics)
        driver.set_thermo(1, {"pe", "press"});
    driver.build();
    if constexpr (dynamics)
    {
        driver.run(frame, 0);
        s.metric("initial_energy", frame.meta.get(kEnergy), "lj");
    }
    Timer timer(s, driver, frame, dynamics ? s.steps(100) : 1);
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "count");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("nonfinite", component::count_nonfinite(frame), 0, "count", "Finite positions and velocities");
    for (const auto& key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto forces = component::values(frame, key);
        s.check_invariant(key.key, std::accumulate(forces.begin(), forces.end(), 0.0) / n, 1e-10, "lj/atom",
                          "Net force per atom vanishes");
    }
}

ATV_PERF_CASE(s, {"md.lj-mixing-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Binary liquid with mixed cutoff LJ",
                  {"sixthpower", "geometric"}})
{
    mixed_liquid<cpu::md::MD>(s, false);
}

ATV_PERF_CASE(s, {"md.lj-mixing-long-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Binary liquid with mixed cutoff LJ and screened Coulomb",
                  {"sixthpower", "geometric"}})
{
    mixed_liquid<cpu::md::MD>(s, true);
}

#ifdef ATV_HAS_EVALUATE
// Evaluate rebuilds the pair table and neighbor list on every call.
ATV_PERF_CASE(s, {"md.lj-mixing-evaluate-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Single-point forces with mixed cutoff LJ",
                  {"sixthpower", "geometric"}})
{
    mixed_liquid<cpu::Evaluate>(s, false);
}

ATV_PERF_CASE(s, {"md.lj-mixing-long-evaluate-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Single-point forces with mixed cutoff LJ and screened Coulomb",
                  {"sixthpower", "geometric"}})
{
    mixed_liquid<cpu::Evaluate>(s, true);
}
#endif
} // namespace
} // namespace atv_perf
