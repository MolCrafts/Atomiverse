#include "../md/snapshot.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/improper_inversion_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "host.h"

#include <cmath>
#include <numbers>
#include <random>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case component.improper.inversion-harmonic-cpu --size 36 --threads 1 --steps 300 --warmup 1 --repeats 1
// 46,656 beads, 22,032 inversions, density 0.8, shifted LJ cutoff 2.5, skin 0.3, all special weights one.
// Time only the mounted inversion term on the frozen melt. For the same energy, forces
// and virial, call inversion/harmonic compute(1,1) after run 0 with comm_modify cutoff 4.
// Best of five alternating samples on one AMD EPYC 9655 thread, LAMMPS 22 Jul 2025 Update 4.
// 300 inversion calls took 0.315761 s here and 1.83966 s in LAMMPS. Separately, five Python
// Evaluate.run calls took 0.135101 s and five LAMMPS run 0 pre yes post no calls took 0.405833 s.
ATV_PERF_CASE(s, {"component.improper.inversion-harmonic-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Harmonic inversion in periodic branched chains",
                  {"periodic"}})
{
    const int side = s.size(36);
    auto frame = component::crystal(side);
    const int n = frame.nlocal();
    const double spacing = std::cbrt(1.0 / 0.8);
    const double half = side * spacing * 0.5;
    std::mt19937_64 rng(1985);
    std::normal_distribution<double> velocity(0, std::numbers::sqrt2);
    frame.rebuild_tag_index(0, n);
    // Even y rows are backbones. The next row supplies one pendant per bead.
    // Translate by half a box to put a backbone bond across the periodic face.
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_x)[i] += i % side < side / 2 ? half : -half;
        // A zigzag backbone gives the neighbouring legs a defined plane before relaxation.
        frame.span(kAtom_z)[i] += i % 2 == 0 ? 0.2 : -0.2;
        frame.span(kAtom_vx)[i] = velocity(rng);
        frame.span(kAtom_vy)[i] = velocity(rng);
        frame.span(kAtom_vz)[i] = velocity(rng);
        if ((i / side) % 2 != 0)
            continue;
        frame.add_bond(i, i + side, 0);
        if (i % side < side - 1)
        {
            frame.add_bond(i, i + 1, 0);
            if (i % side > 0)
                frame.add_improper(i, i - 1, i + 1, i + side, i % 2);
        }
    }
    constexpr double degree = std::numbers::pi / 180;
    cpu::ImproperInversionHarmonic inversion{{75, 65}, {30 * degree, 41 * degree}};
    const auto attach = [spacing, &inversion](auto& driver) {
        driver.set_units("lj");
        driver.set_neighbor(cpu::NeighborList<>{2.5, component::kSkin});
        driver.set_evaluator(cpu::PairLJCut{1, 1, 2.5});
        driver.set_evaluator(cpu::BondHarmonic{{30}, {spacing}});
        driver.set_evaluator_ref(inversion);
    };
    {
        cpu::md::MD melt;
        attach(melt);
        melt.set_integrator(cpu::md::VelocityVerlet{0.002});
        melt.build();
        atv_perf::advance(melt, frame, 100);
    }

    cpu::Evaluate eval;
    attach(eval);
    eval.build();
    Timer timer(s, eval, inversion, frame, s.steps(300));
    timer.warmup();
    timer.measure();
    s.artifact("frozen.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergyImproper);
    s.metric("atoms", n, "atoms");
    s.metric("inversion", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("inversion", energy > 0 && std::isfinite(energy) ? 0 : 1, 0, "count", "Finite inversion energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (const auto value : component::values(frame, key))
            sum += value;
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
