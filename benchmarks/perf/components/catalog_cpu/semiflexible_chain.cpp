/// @brief Mixed angle and dihedral types on chains bending across periodic faces.
#include "../case_cpu.h"
#include "atomiverse/cpu/potentials/angle_cosine_periodic.h"
#include "atomiverse/cpu/potentials/angle_mwlc.h"
#include "atomiverse/cpu/potentials/dihedral_spherical.h"
#include <numbers>

namespace
{
using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::component;

template <const ColKey<int>& Count, const ColKey<int>& Type, class Make>
void time_mixed_chains(Session& s, int steps, Make make, const char* metric, const MetaKey<double>& energy_key)
{
    const auto mixed = [](int side) {
        auto frame = chains(side);
        // Translate by half a lattice spacing so chains straddle all three periodic faces.
        const double shift = 0.5 * frame.box.lengths()[0] / side;
        int axis = 0;
        for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
        {
            for (auto& q : values(frame, key))
                q = frame.box.wrap_axis(q - shift, axis);
            ++axis;
        }
        // NOLINTNEXTLINE(readability-redundant-parentheses): span requires call parentheses around the template argument
        const auto count = frame.span(Count);
        // NOLINTNEXTLINE(readability-redundant-parentheses): span requires call parentheses around the template argument
        auto types = frame.span(Type);
        int index = 0;
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            for (int j = 0; j < count[i]; ++j)
                types(i, j) = index++ % 2;
        }
        return frame;
    };
    check_gradient<Cpu>(s, {mixed, 36, steps, kChains.dt}, make);

    auto frame = mixed(s.size(36));
    auto term = make();
    Cpu::PairLJCut pair(1., 1., kLjCutoff);
    pair.set_special_bonds(1., 1., 1.);
    Cpu::MD md;
    md.set_units("lj");
    md.set_neighbor(Cpu::NeighborList{kLjCutoff, kSkin});
    md.set_evaluator_ref(pair);
    md.set_evaluator_ref(term);
    md.set_integrator(Cpu::VelocityVerlet{kChains.dt});
    Timer timer(s, md, term, frame, s.steps(steps));
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric(metric, frame.meta.get(energy_key), "eps");
    s.check_invariant("nonfinite", count_nonfinite(frame), 0, "count", "finite positions and velocities");
}

// atv_perf run --case component.angle.mwlc-cpu --size 36 --steps 200 --threads 1 --warmup 1 --repeats 1 --json -
// 46,656 atoms at density 0.8, 23,328 alternating angles, periodic chains. LJ cutoff 2.5, skin 0.3.
// Five alternating trials on AMD EPYC 9655, one thread each. Best component time 0.245272 s
// vs LAMMPS 22 Jul 2025 Update 4 Bond 0.31849 s (mwlc only, thermo 1, dt 1e-5, run 200 twice).
// Same melt and CPU, one shared core, best of five alternating warmed calls including neighbor setup.
// Python Evaluate.run(frame) with shifted LJ and MWLC took 25.24 ms vs 28.34 ms for the same LAMMPS run 0.
ATV_PERF_CASE(s, {"component.angle.mwlc-cpu", Backend::cpu, Scope::kernel, "Meltable chain bending", {"default"}})
{
    const auto bend = [] { return cpu::AngleWormLikeChain{{5., 2.7}, {0.8, 1.3}, {4.2, 0.6}, {1., 1.7}}; };
    time_mixed_chains<kAtom_num_angle, kAtom_angle_type>(s, 200, bend, "angle_energy", kEnergyAngle);
}

// atv_perf run --case component.angle.cosine-periodic-cpu --size 36 --steps 600 --threads 1 --warmup 1 --repeats 1
// AMD EPYC 9655, one thread, best of five alternating runs vs LAMMPS 22 Jul 2025 Update 4.
// 46,656 atoms at density 0.8, 23,328 periodic bends alternating (5,+1,3) and (2.7,-1,4), shifted LJ 2.5, skin 0.3.
// Component 0.154390 s vs Bond 0.32485 s (thermo 1, dt 1e-5, run 600 twice).
// Equilibrated snapshot, same size and coefficients, including neighbor setup, best of five warmed calls.
// Python Evaluate.run(frame) 22.28 ms vs run 0 pre yes post no 73.42 ms.
ATV_PERF_CASE(
    s, {"component.angle.cosine-periodic-cpu", Backend::cpu, Scope::kernel, "Periodic cosine bending", {"default"}})
{
    const auto bend = [] { return cpu::AngleCosinePeriodic{{5., 2.7}, {1, -1}, {3, 4}}; };
    time_mixed_chains<kAtom_num_angle, kAtom_angle_type>(s, 600, bend, "angle_energy", kEnergyAngle);
}

// atv_perf run --case component.dihedral.spherical-cpu --size 36 --steps 200 --threads 1 --warmup 1 --repeats 5
// 46,656 atoms, 11,664 periodic torsions, density 0.8, shifted LJ cutoff 2.5, skin 0.3, unit special weights.
// AMD EPYC 9655, one thread, best of five alternating batches, dt 1e-5. Component 0.267596 s vs
// LAMMPS 22 Jul 2025 Update 4 Bond 0.38428 s (spherical only, thermo 1, run 200).
// Same system, five alternating warmed calls including LJ. Python Evaluate.run(frame) 14.145 ms vs run 0 52.615 ms.
ATV_PERF_CASE(
    s, {"component.dihedral.spherical-cpu", Backend::cpu, Scope::kernel, "Coupled spherical torsions", {"default"}})
{
    const auto torsion = [] {
        constexpr double deg = std::numbers::pi / 180;
        constexpr cpu::SphericalTerm a{1.7, 2, 31 * deg, 0.8, 1, 73 * deg, 1.2, 3, -19 * deg, -0.4};
        constexpr cpu::SphericalTerm b{-0.63, 1.25, -41 * deg, 1.3, 2.5, 14 * deg, -0.2, 1, 83 * deg, 0.7};
        constexpr cpu::SphericalTerm c{0.45, 0, 0, 2, 1, 42 * deg, 0.6, 0, 0, 2};
        return cpu::DihedralSpherical{{{a, b}, {c, a}}};
    };
    time_mixed_chains<kAtom_num_dihedral, kAtom_dihedral_type>(s, 200, torsion, "dihedral_energy", kEnergyDihedral);
}
} // namespace
