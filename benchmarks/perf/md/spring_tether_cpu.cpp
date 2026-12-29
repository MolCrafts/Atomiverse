/// @brief A fixed spring on a solute surrounded by a thermal LJ liquid.
/// atv_perf run --case md.spring-tether-cpu --size 36 --steps 100 --threads 1
/// Public Python, 46,656 atoms (512 restrained), 10 warm-up steps per start,
/// best of five alternating MD.run(frame, 100) and LAMMPS 22 Jul 2025 run 100.
/// AMD EPYC 9655, one thread each. Atomiverse 0.851987 s, LAMMPS 1.494867 s.
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/fix_spring_tether.h"
#include "atomiverse/cpu/frame/group_mask.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.spring-tether-cpu", Backend::cpu, Scope::steady_loop, "Solute COM tether in LJ liquid", {"lj"}})
{
    const int side = s.size(36);
    auto frame = component::liquid(side);
    frame.block("atoms").insert("group_mask", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    const auto mask = frame.span(cpu::kAtomGroupMask);
    const int half = side / 8;
    const auto central = [side, half](int k) { return k >= side / 2 - half && k < side / 2 + half; };
    for (int i = 0; i < frame.nlocal(); ++i)
        mask[i] = central(i % side) && central(i / side % side) && central(i / side / side) ? 3 : 1;

    const double mid = frame.box.lengths()[0] / 2;
    cpu::md::FixSpringTether tether(2, {mid - 3, std::nullopt, mid - 1}, 1, 2);
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_integrator(cpu::md::VelocityVerlet{component::kLiquid.dt});
    sim.set_neighbor(cpu::NeighborList<>{component::kLjCutoff, component::kSkin});
    sim.set_evaluator(cpu::PairLJCut{1, 1, component::kLjCutoff});
    sim.on(md::Phase::post_force).add_ref(tether, tether.default_bindings().front().order);
    sim.build();
    sim.run(frame, 0);
    Timer timer(s, sim, frame, s.steps(100));
    timer.warmup();
    timer.measure();

    s.metric("atoms", frame.nlocal(), "count");
    s.metric("spring_energy", tether.last_energy(), "lj");
    bool finite = std::isfinite(frame.meta.get(kEnergy)) && std::isfinite(tether.last_energy());
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
    {
        finite =
            finite && std::ranges::all_of(component::values(frame, key), [](double v) { return std::isfinite(v); });
    }
    s.check_invariant("finite", finite ? 0 : 1, 0, "flag", "Finite positions, velocities and energies");
    const auto center = tether.com();
    const double extension = std::hypot(center[0] - (mid - 3), center[2] - (mid - 1)) - 1;
    s.check_invariant("signed_force", std::abs(tether.signed_force() - 2 * extension), 1e-10, "lj",
                      "The signed load at the final group center equals stiffness times extension");
}
} // namespace
