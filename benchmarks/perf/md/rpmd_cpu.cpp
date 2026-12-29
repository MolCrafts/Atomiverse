/// @brief Four translated argon beads in a sheared cell at 0.02071 atoms/Å³.
// atv_perf run --case md.rpmd-cpu --size 37 --threads 4 (100 steps, one warm-up, best of five).
// AMD EPYC 9655, four active threads, one-minute load 89–97, 50,653 atoms.
// Native 1.771 s, Python Rpmd.run(frame, 100) 2.307 s. The analytic two-bead
// solution checks accuracy and has no corresponding bulk execution time.
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/rpmd.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "lj_liquid.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.rpmd-cpu", Backend::cpu, Scope::warm_e2e, "Four-bead triclinic LJ ring", {"periodic"}})
{
    const int side = s.size(37);
    if (side < 5 || side > 1290)
        throw UsageError("choose a lattice side in [5,1290]");
    auto frame = liquid::make_liquid(side, .02071, false);
    auto shear = Mat3::diagonal(1., 1., 1.);
    shear(0, 1) = .15;
    shear(0, 2) = .05;
    shear(1, 2) = .1;
    frame.box = cpu::Box(shear * frame.box.length(0));
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto z = frame.span(kAtom_z);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const Vec3 q = shear * Vec3{x[i], y[i], z[i]};
        x[i] = q[0];
        y[i] = q[1];
    }
    std::vector<cpu::Frame> beads(4, frame);
    for (int b = 0; b < 4; ++b)
    {
        auto xb = beads[b].span(kAtom_x);
        for (int i = 0; i < frame.nlocal(); ++i)
            xb[i] += .01 * b;
    }
    cpu::path::Rpmd ring(4, liquid::kTemperature, .001, 0, liquid::kUnits);
    ring.set_evaluator(cpu::PairLJCut{liquid::kEps, liquid::kSigma, liquid::kCutoff});
    ring.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, .3});
    ring.initialize(std::move(beads), true);
    const auto steps = s.steps(100);
    auto advance = [&] { ring.run(frame, steps); };
    ring.run(frame, 0);
    s.warmup(advance);
    const double initial = ring.total_energy();
    const double kinetic = ring.kinetic();
    s.measure(static_cast<double>(steps), "step", advance);
    s.check_invariant("nve_energy_change", (ring.total_energy() - initial) / kinetic, 2e-3, "fraction of E_kin",
                      "Velocity Verlet with exact free-ring rotations conserves the Hamiltonian to second order.");
    s.metric("atoms", frame.nlocal(), "count");
}
} // namespace
