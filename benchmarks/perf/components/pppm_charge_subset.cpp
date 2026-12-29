/// @brief Sparse charge assignment on a liquid, timed inside the matched Coulomb split.
#include "atomiverse/cpu/longrange/pppm.h"
#include "atomiverse/cpu/potentials/coul_long.h"
#include "host.h"

namespace
{
using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::component;
// Full split via Python MD.run(frame, 40) and LAMMPS 22 Jul 2025 Update 4
// run 40 pre no, best of five alternating samples after five warm steps.
// 50,000 LJ liquid sites at density 0.8, 5,000 scattered ±0.75, fixed neighbors,
// parameters below, one thread on AMD EPYC 9655. Per step 5.902 ms vs 79.117 ms.
ATV_PERF_CASE(s, {"component.kspace.pppm-charge-subset-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Charge threshold on the ik PPPM mesh in a sparse electrolyte",
                  {"default"}})
{
    auto frame = liquid(s.size(36));
    {
        Cpu::MD melt;
        melt.set_units("lj");
        melt.set_neighbor(Cpu::NeighborList{kLjCutoff, kSkin});
        melt.set_evaluator(Cpu::PairLJCut{1.0, 1.0, kLjCutoff});
        melt.set_integrator(Cpu::VelocityVerlet{kLiquid.dt});
        melt.build();
        melt.run(frame, kLiquid.steps);
    }
    auto charges = values(frame, kAtom_charge);
    std::ranges::fill(charges, 0.0);
    const auto pairs = std::ssize(charges) / 20;
    std::fill_n(charges.begin(), pairs, 0.75);
    std::fill_n(charges.begin() + pairs, pairs, -0.75);
    std::mt19937_64 rng(37291); // NOLINT(bugprone-random-generator-seed): reproducible site selection
    std::ranges::shuffle(charges, rng);

    cpu::KSpacePPPM mesh{0.9, {48, 48, 48}, 5, std::nullopt, 0.125};
    Cpu::MD md;
    md.set_units("lj");
    md.set_neighbor(Cpu::NeighborList{3.5, kSkin});
    md.set_evaluator(cpu::CoulLong{0.9, 3.5});
    md.set_evaluator_ref(mesh);
    md.set_integrator(Cpu::VelocityVerlet{1e-12});
    md.build();
    Timer timer(s, md, mesh, frame, s.steps(40));
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("charged", 2 * pairs, "count");
    s.check_invariant("nonfinite", count_nonfinite(frame), 0.0, "count", "finite positions and velocities");
}
} // namespace
