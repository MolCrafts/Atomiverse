// atv_perf run --case md.hybrid-bonded-cpu --steps 100 --threads 1 --warmup 1 --repeats 1
// 2,000 chains of 25 beads, reduced density 0.8, LJ cutoff 2.5, skin 0.3.
// Five steps before the timed trajectory, unshifted pairs, special weights 0/0/0.5.
// Best of five alternating samples on an AMD EPYC 9655, one thread each.
// Native 1.062275 s, Python MD.run 1.144650 s (compile separately 0.052510 s).
// LAMMPS 22 Jul 2025 Update 4, fix nve, dt 0.0002, run 100 post no, 1.208751 s.
#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#ifdef ATV_HAS_EVALUATE
#include "atomiverse/cpu/evaluate/evaluate.h"
#endif
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/class2/angle_class2.h"
#include "atomiverse/cpu/potentials/class2/bond_class2.h"
#include "atomiverse/cpu/potentials/dihedral_fourier.h"
#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"
#include "atomiverse/cpu/potentials/improper_cvff.h"
#include "atomiverse/cpu/potentials/improper_harmonic.h"
#include "atomiverse/cpu/potentials/internal/bonded_types.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <array>
#include <cmath>
#include <memory>
#include <numbers>
#include <utility>
#include <vector>

namespace
{
using namespace ATV;
using namespace atv_perf;

constexpr int length = 25;
constexpr int layer_size = length * 40;
constexpr int melt_size = layer_size * 50;

void prepare_hybrid_melt(auto& driver, cpu::Frame& initial)
{
    const int n = initial.nlocal();
    const int layers = n / layer_size;
    const double spacing = std::cbrt(1.0 / 0.8);
    initial.box = cpu::Box::orthorhombic(length * spacing, 40 * spacing, layers * spacing);
    for (int i = 0; i < n; ++i)
    {
        const int j = i % length;
        const int layer = i / layer_size;
        initial.span(kAtom_tag)[i] = i + 1;
        initial.span(kAtom_type)[i] = 0;
        initial.span(kAtom_mass)[i] = 1;
        initial.span(kAtom_x)[i] = (j + 0.5) * spacing;
        initial.span(kAtom_y)[i] = (i / length % 40 + 0.5) * spacing + 0.17 * std::cos(1.7 * j);
        initial.span(kAtom_z)[i] = (layer + 0.5) * spacing + 0.17 * std::sin(1.7 * j);
        initial.span(kAtom_vx)[i] = 0.5 * std::sin(0.31 * i);
        initial.span(kAtom_vy)[i] = 0.5 * std::sin(0.31 * i + 1);
        initial.span(kAtom_vz)[i] = 0.5 * std::sin(0.31 * i + 2);
    }
    initial.rebuild_tag_index(0, n);
    for (int i = 0; i < n; ++i)
    {
        const int j = i % length;
        const int type = 1 + j % 2;
        if (j + 1 < length)
            initial.add_bond(i + 1, i + 2, type);
        if (j + 2 < length)
            initial.add_angle(i + 1, i + 2, i + 3, type);
        if (j + 3 < length)
        {
            initial.add_dihedral(i + 1, i + 2, i + 3, i + 4, type);
            initial.add_improper(i + 3, i + 2, i + 1, i + 4, type);
        }
    }
    initial.build_special_list();
    driver.set_units("lj");
    driver.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
    using Types = cpu::internal::BondedTypes;
    const auto attach = [&](auto first, auto second, int key) {
        auto types = std::make_shared<Types>(std::vector<std::array<int, 3>>{{1, 0, 0}, {2, 1, key}});
        Types::assign(types, first, 0);
        Types::assign(types, second, 1);
        driver.set_evaluator(std::move(first));
        driver.set_evaluator(std::move(second));
    };
    constexpr double rad = std::numbers::pi / 180;
    attach(cpu::BondHarmonic{{42}, {1.19}}, cpu::BondClass2{{{2, 1.34, 32, -2, 1.5}}}, 2);
    attach(cpu::AngleHarmonic{{8}, {106 * rad}},
           cpu::AngleClass2{{{2, 111 * rad, 11, -1, 0.7, 1.2, 1.21, 1.38, 0.8, -0.35, 1.24, 1.32}}}, 2);
    attach(cpu::DihedralMultiHarmonic{{{0.3, -0.8, 0.25, 0.5, -0.11}}}, cpu::DihedralFourier{{{{0.72, 3, 37 * rad}}}},
           0);
    attach(cpu::ImproperHarmonic{{0.83}, {0}}, cpu::ImproperCvff{{0.41}, {-1}, {2}}, 0);
    cpu::PairLJCut pair({{0, 0, 1, 1}}, 2.5);
    pair.set_special_bonds(0, 0, 0.5);
    pair.set_energy_shift(false);
    driver.set_evaluator(std::move(pair));
}

ATV_PERF_CASE(s, {"md.hybrid-bonded-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Interleaved bond, angle, dihedral and improper styles in an LJ chain melt",
                  {"periodic"}})
{
    cpu::Frame initial(melt_size);
    cpu::md::MD md;
    prepare_hybrid_melt(md, initial);
    md.set_integrator(cpu::md::VelocityVerlet{0.0002});
    md.build();
    advance(md, initial, 5);
    s.check_oracle("warm_energy", initial.meta.get(kEnergy), 196245.44850046048, 0, 1e-8, "lj",
                   "LAMMPS 22 Jul 2025 Update 4, 50000 beads as above, fix nve, dt 0.0002, run 5, unnormalized pe");
    cpu::Frame frame(initial);
    Timer timer(s, md, frame, s.steps(100));
    timer.set_reset([&] {
        md.run(initial, 0);
        frame = initial;
        md.run(frame, 0);
    });
    timer.warmup();
    timer.measure();
    s.metric("atoms", melt_size, "atoms");
    const double energy = frame.meta.get(kEnergy);
    s.metric("potential", energy, "lj");
    s.check_invariant("energy", std::isfinite(energy) ? 0 : 1, 0, "count", "Finite energy after integration");
}

#ifdef ATV_HAS_EVALUATE
// atv_perf run --case md.hybrid-bonded-evaluate-cpu --size 250000 --threads 1 --warmup 1 --repeats 1
// Same 25-bead chains and LJ settings as above, best of five alternating trials,
// one AMD EPYC 9655 thread each. LAMMPS 22 Jul 2025 Update 4, run 0 pre yes post no.
// 250,000 beads: Atomiverse 0.171907 s, LAMMPS 0.292248 s.
// --size 50000: Atomiverse 0.038555 s, LAMMPS 0.051695 s.
//
// --size counts beads in complete layers of 40 chains. Each layer repeats the
// same periodic environment, so the unnormalized energy scales with layer count.
ATV_PERF_CASE(s, {"md.hybrid-bonded-evaluate-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "One force evaluation on a fresh hybrid melt (--size in beads)",
                  {"periodic"}})
{
    const int beads = s.size(250000);
    if (beads < 6 * layer_size || beads % layer_size != 0)
        throw UsageError("Use a multiple of 1000 beads with at least six layers for the neighbor cutoff");
    cpu::Frame initial(beads);
    cpu::Evaluate eval;
    prepare_hybrid_melt(eval, initial);
    eval.build();
    cpu::Frame frame;
    Timer timer(s, eval, frame, 1);
    timer.set_reset([&] { frame = initial; });
    timer.warmup();
    timer.measure();
    s.metric("atoms", beads, "atoms");
    const double energy = frame.meta.get(kEnergy);
    s.metric("potential", energy, "lj");
    s.check_oracle("energy", energy, 196254.10486175749 * beads / melt_size, 0, 1e-8, "lj",
                   "LAMMPS 22 Jul 2025 Update 4, run 0, unnormalized pe of 50000 beads scaled by layer count");
}
#endif
} // namespace
