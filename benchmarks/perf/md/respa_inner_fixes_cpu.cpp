/// @brief rRESPA on 23,328 charged dimers in a shifted LJ liquid at density 0.8.
/// atv_perf run --case md.respa-inner-fixes-cpu --size 36 --steps 100 --threads 1
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/fix_addforce.h"
#include "atomiverse/cpu/dynamics/fix_efield.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.respa-inner-fixes-cpu", Backend::cpu, Scope::steady_loop, "Inner field and outer load", {"lj"}})
{
    const int side = s.size(36);
    auto frame = component::ionic(side);
    const auto thermal = component::liquid(side);
    for (const auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
        std::ranges::copy(component::values(thermal, key), component::values(frame, key).begin());
    for (int i = 0; i < frame.nlocal(); ++i)
        frame.span(kAtom_type)[i] = i % 2 + 1;
    frame.build_special_list();

    cpu::PairLJCut pair{1, 1, component::kLjCutoff};
    pair.set_special_bonds(0, 0, 0);
    md::Respa schedule({4});
    schedule.set_level(md::RespaTerm::efield, 1);
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_respa(std::move(schedule));
    sim.set_integrator(cpu::md::VelocityVerlet{component::kLiquid.dt});
    sim.set_neighbor(cpu::NeighborList<>{component::kLjCutoff, component::kSkin});
    sim.set_evaluator(std::move(pair));
    sim.set_evaluator(cpu::BondHarmonic{{100.0}, {1.1}});
    sim.set_evaluator(cpu::md::FixEfield{0.31, -0.13, 0.23});
    sim.set_evaluator(cpu::md::FixAddForce{-0.19, 0.27, 0.08, 2});
    sim.build();
    sim.run(frame, 0);
    Timer timer(s, sim, frame, s.steps(100));
    timer.warmup();
    timer.measure();

    s.metric("atoms", frame.nlocal(), "count");
    const auto fx = component::values(frame, kAtom_fx);
    // Bond, pair and field have zero net force. Only the load survives.
    const double mean = std::accumulate(fx.begin(), fx.end(), 0.0) / frame.nlocal();
    s.check_invariant("mean_fx", std::abs(mean + 0.095), 1e-10, "lj", "One load per dimer");
    s.check_invariant("finite", std::isfinite(frame.meta.get(kEnergy)) ? 0 : 1, 0, "flag", "Finite endpoint energy");
}
} // namespace
