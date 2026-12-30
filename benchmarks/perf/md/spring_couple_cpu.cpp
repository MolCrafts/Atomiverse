/// @brief Two mobile halves of a thermal LJ liquid coupled by a projected spring.
// atv_perf run --case md.spring-couple-cpu --size 36 --steps 100 --threads 1 --warmup 1 --repeats 1
// AMD EPYC 9655, one thread each, 46,656 LJ atoms at density 0.8, unshifted cutoff 2.5.
// Best of five alternating trials from the same thermal start after 10 Verlet steps.
// Native 0.636873 s, Python MD.run(frame, 100) 0.638753 s, LAMMPS 22 Jul 2025 run 100 post no 1.261760 s.
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/fix_spring_couple.h"
#include "atomiverse/cpu/frame/group_mask.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(
    s, {"md.spring-couple-cpu", Backend::cpu, Scope::steady_loop, "Coupled centers of mass in LJ liquid", {"lj"}})
{
    const int side = s.size(36);
    auto frame = component::liquid(side);
    frame.block("atoms").insert("group_mask", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    const auto mask = frame.span(cpu::kAtomGroupMask);
    const auto tags = frame.span(kAtom_tag);
    for (int i = 0; i < frame.nlocal(); ++i)
        mask[i] = tags[i] < frame.nlocal() / 2 ? 1 : 2;
    const cpu::Frame initial(frame);
    cpu::Frame restart(initial);
    cpu::md::FixSpringCouple spring(2.5, 1, 2, {0.5, std::nullopt, -1}, 1);
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_integrator(cpu::md::VelocityVerlet{component::kLiquid.dt});
    sim.set_neighbor(cpu::NeighborList<>{component::kLjCutoff, component::kSkin});
    cpu::PairLJCut pair(1, 1, component::kLjCutoff);
    pair.set_energy_shift(false);
    sim.set_evaluator(std::move(pair));
    sim.on(md::Phase::post_force).add_ref(spring, spring.default_bindings().front().order);
    sim.build();
    Timer timer(s, sim, frame, s.steps(100));
    timer.set_reset([&] {
        // Switch frames to invalidate the neighbor list before restoring the same thermal start.
        sim.run(restart, 0);
        frame = initial;
        sim.run(frame, 10);
    });
    timer.warmup();
    timer.measure();

    s.metric("atoms", frame.nlocal(), "count");
    s.metric("potential_energy", frame.meta.get(kEnergy), "lj");
    s.metric("spring_energy", spring.last_energy(), "lj");
    bool finite = std::isfinite(frame.meta.get(kEnergy)) && std::isfinite(spring.last_energy());
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
    {
        finite =
            finite && std::ranges::all_of(component::values(frame, key), [](double v) { return std::isfinite(v); });
    }
    s.check_invariant("finite", finite ? 0 : 1, 0, "flag", "Finite positions, velocities and energies");
    const auto a = spring.com_a();
    const auto b = spring.com_b();
    const double extension = std::hypot(b[0] - a[0] - 0.5, b[2] - a[2] + 1) - 1;
    s.check_invariant("signed_force", std::abs(spring.signed_force() - 2.5 * extension), 1e-10, "lj",
                      "Signed load equals stiffness times extension");
    s.check_invariant("energy", std::abs(spring.last_energy() - 1.25 * extension * extension), 1e-10, "lj",
                      "Harmonic energy of the projected displacement");
}
} // namespace
