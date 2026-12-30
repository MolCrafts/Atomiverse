/// @brief Steer the outer two quarter slabs of a thermal LJ liquid along their separation.
/// atv_perf run --case md.smd-couple-cpu --size 36 --steps 100 --threads 1 --warmup 1 --repeats 1
/// 46,656 atoms at density 0.8, dt 0.002, cutoff 2.5, skin 0.3. AMD EPYC 9655, one thread each.
/// Best of five alternating runs from identical starts after 100 warm-up steps each.
/// Native 0.549665 s versus LAMMPS 22 Jul 2025 Update 4 (run 100 pre no post no) 1.553939 s.
/// Separate alternating comparison, Python MD.run(frame, 100) 0.635600 s versus LAMMPS 1.501956 s.
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/fix_smd_cvel.h"
#include "atomiverse/cpu/frame/group_mask.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.smd-couple-cpu", Backend::cpu, Scope::steady_loop, "Coupled COM steering in LJ liquid", {"lj"}})
{
    auto frame = component::liquid(s.size(36));
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    const auto mask = frame.span(cpu::kAtomGroupMask);
    const double quarter = frame.box.length(0) / 4;
    const auto x = frame.span(kAtom_x);
    for (int i = 0; i < frame.nlocal(); ++i)
        mask[i] = x[i] < quarter ? 2 : (x[i] > 3 * quarter ? 4 : 0);

    constexpr auto track = cpu::md::FixSmdCvel::Axis::automatic;
    constexpr double speed = 0.4;
    cpu::md::FixSmdCvel pull(2.5, speed, 2, 4, {track, track, track});
    cpu::md::MD sim;
    sim.set_units("lj");
    if (s.threads() > 0)
        sim.set_threads(s.threads());
    sim.set_integrator(cpu::md::VelocityVerlet{component::kLiquid.dt});
    sim.set_neighbor(cpu::NeighborList<>{component::kLjCutoff, component::kSkin});
    sim.set_evaluator(cpu::PairLJCut{1, 1, component::kLjCutoff});
    sim.on(md::Phase::post_force).add_ref(pull, pull.default_bindings().front().order);
    sim.build();
    sim.run(frame, 0);
    const auto steps = s.steps(100);
    Timer timer(s, sim, frame, steps);
    timer.warmup();
    const double target = pull.next_target();
    timer.measure();

    const double expected = target + speed * component::kLiquid.dt * static_cast<double>(steps) * s.repeats();
    s.check_invariant("target", std::abs(pull.next_target() - expected), 1e-9, "lj", "One target advance per step");
    s.check_invariant("finite",
                      std::isfinite(pull.accumulated_work()) && std::isfinite(frame.meta.get(kEnergy)) ? 0 : 1, 0,
                      "flag", "Finite work and energy");
    double net = 0;
    for (const auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto force = component::values(frame, key);
        net += std::abs(std::accumulate(force.begin(), force.end(), 0.0));
    }
    s.check_invariant("force_balance", net, 1e-8, "lj", "Internal forces sum to zero");
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("energy", frame.meta.get(kEnergy), "lj");
    s.metric("work", pull.accumulated_work(), "lj");
}
} // namespace
