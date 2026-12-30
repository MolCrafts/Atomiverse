/// @brief Physical-mass LJ ring with local PILE and contracted slow forces.
// atv_perf run --case md.rpmd-pile-cpu --size 37 --steps 100 --threads 8 --repeats 5 --json -
// AMD EPYC 9655, load 133-148, 8 active threads, 50,653 atoms per bead.
// One warm-up, best of five 100-step runs: native 3.565 s, Python Rpmd.run
// 3.885 s (same lattice and velocity law, NumPy default_rng seed 20261029).
// Closed form, Ceriotti et al., JCP 133, 124104 (2010), no reference runtime.
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/rpmd.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "lj_liquid.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.rpmd-pile-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Eight LJ beads with local PILE and three slow beads",
                  {"lj"}})
{
    const int side = s.size(37);
    if (side < 6 || side > 1290)
        throw UsageError("RPMD liquid needs a side in [6,1290]");
    auto frame = liquid::make_liquid(side, 0.0177, false);
    auto mass = frame.span(kAtom_mass);
    for (int i = 1; i < frame.nlocal(); i += 2)
        mass[i] = 20.;
    cpu::path::Rpmd ring(8, liquid::kTemperature, .0005, 0., liquid::kUnits);
    ring.set_local_pile(.02, 41);
    ring.set_evaluator(cpu::PairLJCut{.00936, liquid::kSigma, liquid::kCutoff});
    ring.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 1.});
    ring.set_slow_evaluator(cpu::PairLJCut{.00104, liquid::kSigma, liquid::kCutoff}, 3);
    for (int a = 0; a < 3; ++a)
        ring.slow_evaluators(a, 3).set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 1.});
    ring.run(frame, 0);
    const auto steps = s.steps(100);
    auto run = [&] { ring.run(frame, steps); };
    s.warmup(run);
    s.measure(static_cast<double>(steps), "step", run);
    s.metric("atoms", frame.nlocal(), "count");
    s.check_invariant("finite", std::isfinite(ring.total_energy()) ? 0 : 1, 0, "flag", "Finite ring Hamiltonian");
}
} // namespace
