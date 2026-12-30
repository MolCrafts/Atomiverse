/// @brief Two mobile halves of a thermal LJ liquid coupled by a projected spring.
/// atv_perf run --case md.spring-couple-cpu --size 36 --steps 100 --threads 1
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
    cpu::md::FixSpringCouple spring(2.5, 1, 2, {0.5, std::nullopt, -1}, 1);
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_integrator(cpu::md::VelocityVerlet{component::kLiquid.dt});
    sim.set_neighbor(cpu::NeighborList<>{component::kLjCutoff, component::kSkin});
    sim.set_evaluator(cpu::PairLJCut{1, 1, component::kLjCutoff});
    sim.on(md::Phase::post_force).add_ref(spring, spring.default_bindings().front().order);
    sim.build();
    sim.run(frame, 0);
    Timer timer(s, sim, frame, s.steps(100));
    timer.warmup();
    timer.measure();

    s.metric("atoms", frame.nlocal(), "count");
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
