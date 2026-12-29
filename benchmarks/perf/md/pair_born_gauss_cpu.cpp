// atv_perf run --case md.pair-born-gauss-cpu --threads 1 --repeats 1 --artifacts snapshots
// 50,653 atoms at 0.0177 Å⁻³, seed 20261029, 100 untimed 5 fs steps, types by tag parity.
// Compare the same metal-unit snapshot with LAMMPS 22 Jul 2025 Update 4,
// born/gauss 8.5, skin 0.3, run 0 pre yes post no with pair pressure.
// AMD EPYC 9655, one thread, best of five alternating calls per comparison, 50,653 atoms.
// Native 33.830 ms vs 78.123 ms. Python Evaluate.run 37.440 ms vs 77.858 ms.

#include <array>
#include <map>

#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_born_gauss.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "lj_liquid.h"
#include "snapshot.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.pair-born-gauss-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Binary liquid with a Born wall and Gaussian well",
                  {"periodic"}})
{
    const int side = s.size(37);
    if (side < 5 || side > 1290)
        throw UsageError("choose a lattice side in [5,1290]");
    auto frame = liquid::make_liquid(side, 0.0177, false);
    cpu::md::MD melt;
    melt.set_units("metal");
    melt.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 0.3});
    melt.set_integrator(cpu::md::VelocityVerlet{0.005});
    melt.set_evaluator(cpu::PairLJCut{liquid::kEps, liquid::kSigma, liquid::kCutoff});
    melt.build();
    atv_perf::advance(melt, frame, 100);
    const int n = frame.nlocal();
    for (int i = 0; i < n; ++i)
        frame.span(kAtom_type)[i] = static_cast<int>(frame.span(kAtom_tag)[i] % 2);

    std::map<std::pair<int, int>, std::array<double, 5>> coeffs;
    for (int i = 0; i < 2; ++i)
    {
        for (int j = i; j < 2; ++j)
        {
            const double scale = 1 - 0.1 * (i + j);
            coeffs[{i, j}] = {scale * 8.2464e13, 12.48, scale * 0.042644277, 0.44, 3.56};
        }
    }
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 0.3});
    eval.set_evaluator(cpu::PairBornGauss{coeffs, liquid::kCutoff});
    eval.build();
    Timer timer(s, eval, frame, 1);
    timer.warmup();
    timer.measure();
    s.artifact("snapshot.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergy);
    s.metric("atoms", n, "atoms");
    s.metric("potential", energy, "eV");
    s.check_invariant("pair energy", energy - frame.meta.get(kEnergyPair), 0, "eV", "Only pair forces are active");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "eV/angstrom", "Zero net force per atom");
    }

    // Count on a nonzero cross energy with the diagonal amplitudes switched off.
    coeffs[{0, 0}] = coeffs[{1, 1}] = {0, 1, 0, 1, 0};
    cpu::Evaluate cross;
    cross.set_units("metal");
    cross.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 0.3});
    cross.set_evaluator(cpu::PairBornGauss{coeffs, liquid::kCutoff});
    cross.build();
    cross.run(frame);
    s.check_invariant("cross pairs", frame.meta.get(kEnergyPair) != 0 ? 0 : 1, 0, "", "Unlike types interact");
}
} // namespace
