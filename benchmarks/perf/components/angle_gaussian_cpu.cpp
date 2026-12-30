// atv_perf run --case component.angle.gaussian-cpu --size 36 --steps 200 --threads 1
// 46,656 beads at density 0.8, 44,064 alternating two- and three-peak bends in chains of length 36.
// Unshifted LJ cutoff 2.5, skin 0.3, all special weights one. Freeze after 100 steps.
// Use --warmup 1 --repeats 1 --artifacts snapshots. Best of five alternating samples
// on one AMD EPYC 9655 thread against LAMMPS 22 Jul 2025 Update 4. With global energy
// and virial, 200 launches took 0.391101 s vs 0.933906 s for AngleGaussian::compute(1, 1).
// Five Python Evaluate.run calls took 0.232952 s vs 0.735389 s for five run 0 pre yes post no calls.
#include "../md/snapshot.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/potentials/angle_gaussian.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "host.h"

#include <numbers>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"component.angle.gaussian-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Gaussian mixture bends in a periodic bead-spring melt",
                  {"periodic"}})
{
    const int side = s.size(36);
    auto frame = component::typed_liquid(side);
    const int n = frame.nlocal();
    const double spacing = std::cbrt(1.0 / 0.8);
    auto x = frame.span(kAtom_x);
    for (int i = 0; i < n; i += side)
        std::rotate(x + i, x + i + (i / side) % side, x + i + side);
    for (int i = 0; i < n; ++i)
        frame.span(kAtom_tag)[i] = i + 1;
    frame.rebuild_tag_index(0, n);
    for (int i = 0; i < n; ++i)
    {
        if (i % side + 1 < side)
            frame.add_bond(i + 1, i + 2, 1);
        if (i % side + 2 < side)
            frame.add_angle(i + 1, i + 2, i + 3, 1 + i % 2);
    }
    const auto attach = [spacing](auto& driver) {
        driver.set_units("lj");
        driver.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
        cpu::PairLJCut pair(1, 1, 2.5);
        pair.set_energy_shift(false);
        driver.set_evaluator(std::move(pair));
        driver.set_evaluator(cpu::BondHarmonic{{0, 30}, {0, spacing}});
    };
    cpu::md::MD melt;
    attach(melt);
    melt.set_integrator(cpu::md::VelocityVerlet{0.002});
    melt.build();
    atv_perf::advance(melt, frame, 100);

    constexpr double deg = std::numbers::pi / 180;
    cpu::AngleGaussian angle({1., 1.2, 0.85}, {{{1., 1., 0.}},
                                               {{.43, .51, 88 * deg}, {.78, .74, 119 * deg}},
                                               {{.64, .64, 95 * deg}, {.51, .47, 124 * deg}, {.23, .65, 146 * deg}}});
    cpu::Evaluate eval;
    attach(eval);
    eval.set_evaluator_ref(angle);
    eval.build();
    Timer timer(s, eval, angle, frame, s.steps(200));
    timer.warmup();
    timer.measure();
    s.artifact("melt.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergyAngle);
    s.metric("atoms", n, "atoms");
    s.metric("angle", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("bending", std::isfinite(energy) ? 0 : 1, 0, "count", "Finite bending energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }

    // Each even-length chain has (side - 2) / 2 bends of each alternating type.
    const int per_type = (n / side) * ((side - 2) / 2);
    const auto& temperature = angle.temperature();
    const double drop = per_type * (temperature[1] + temperature[2]) * std::numbers::ln2;
    auto peaks = angle.peaks();
    for (auto& row : peaks)
    {
        for (auto& peak : row)
            peak[0] *= 2;
    }
    cpu::Evaluate doubled;
    doubled.set_units("lj");
    doubled.set_evaluator(cpu::AngleGaussian{temperature, std::move(peaks)});
    doubled.run(frame);
    s.check_invariant("area_scaling", energy - frame.meta.get(kEnergyAngle) - drop, 1e-10 * drop, "lj",
                      "Doubling all peak areas lowers each bend energy by T ln(2) at fixed geometry");
}
} // namespace
