/// @file benchmarks/perf/components/catalog_cpu.cpp
/// @brief The component cases of the CPU.
#ifdef ATV_HAS_PATH
#include "atomiverse/cpu/bias/abf.h"
#endif
#include "atomiverse/cpu/dynamics/barostat.h"
#include "atomiverse/cpu/dynamics/brownian.h"
#include "atomiverse/cpu/dynamics/fix_aveforce.h"
#include "atomiverse/cpu/dynamics/fix_csvr.h"
#include "atomiverse/cpu/dynamics/fix_dfield.h"
#include "atomiverse/cpu/dynamics/fix_force_projection.h"
#include "atomiverse/cpu/dynamics/fix_gravity.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/dynamics/fix_oscillating_efield.h"
#include "atomiverse/cpu/dynamics/fix_setforce.h"
#include "atomiverse/cpu/dynamics/fix_smd_cvel.h"
#include "atomiverse/cpu/dynamics/fix_spring_self.h"
#include "atomiverse/cpu/dynamics/fix_viscous.h"
#include "atomiverse/cpu/dynamics/fix_wall_lj.h"
#include "atomiverse/cpu/dynamics/fix_wall_morse.h"
#include "atomiverse/cpu/dynamics/fix_wall_reflect.h"
#include "atomiverse/cpu/dynamics/fix_wall_region.h"
#include "atomiverse/cpu/dynamics/nose_hoover.h"
#include "atomiverse/cpu/dynamics/nve_limit.h"
#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/cpu/minimize/fire.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/sd.h"
#include "atomiverse/cpu/potentials/angle_charmm.h"
#include "atomiverse/cpu/potentials/angle_cosine_squared.h"
#include "atomiverse/cpu/potentials/angle_fourier.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/angle_mwlc.h"
#include "atomiverse/cpu/potentials/bond_fene.h"
#include "atomiverse/cpu/potentials/bond_fene_expand.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/bond_morse.h"
#include "atomiverse/cpu/potentials/bond_table.h"
#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_table.h"
#include "atomiverse/cpu/potentials/pair_buck.h"
#include "atomiverse/cpu/potentials/pair_coul_soft.h"
#include "atomiverse/cpu/potentials/pair_damped_coulomb.h"
#include "atomiverse/cpu/potentials/pair_dpd.h"
#include "atomiverse/cpu/potentials/pair_lj_expand.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"
#include "atomiverse/cpu/potentials/pair_mie_cut.h"
#include "atomiverse/cpu/potentials/pair_morse.h"
#include "atomiverse/cpu/potentials/pair_table.h"
#include "atomiverse/cpu/potentials/pair_wca.h"
#include "atomiverse/cpu/potentials/pair_yukawa.h"
#ifdef ATV_HAS_KSPACE
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/longrange/pme.h"
#include "atomiverse/cpu/longrange/pppm.h"
#include "atomiverse/cpu/potentials/periodic_fmm.h"
#endif

#define ATV_COMPONENT_BACKEND Cpu
#define ATV_COMPONENT_NAMESPACE cpu
#define ATV_COMPONENT_SUFFIX "-cpu"
#include "catalog.h"
#include "pore.h"

// The rows below run on the CPU only. Move a row to catalog.h, and its header to
// both files, once it runs on CUDA too.
namespace
{
using namespace ATV;

/// Even samples of a function, for the tabulated terms.
struct Samples
{
    std::vector<double> x, energy, force;

    template <class Energy, class Force>
    Samples(double from, double to, int count, Energy energy_of, Force force_of)
    {
        for (int i = 0; i < count; ++i)
        {
            x.push_back(from + (to - from) * i / (count - 1));
            energy.push_back(energy_of(x.back()));
            force.push_back(force_of(x.back()));
        }
    }
};

cpu::PairTable tabulated_pair()
{
    const Samples lj(
        0.8, 2.5, 2000, [](double r) { return 4 * (std::pow(r, -12) - std::pow(r, -6)); },
        [](double r) { return 24 * (2 * std::pow(r, -13) - std::pow(r, -7)); });
    return {lj.x, lj.energy, lj.force, 4096};
}

cpu::BondTable tabulated_bond()
{
    const Samples spring(
        0.5, 1.5, 200, [](double r) { return 30 * (r - 1) * (r - 1); }, [](double r) { return -60 * (r - 1); });
    return {{spring.x}, {spring.energy}, {spring.force}, 1024};
}

cpu::DihedralTable tabulated_dihedral()
{
    const Samples torsion(
        -std::numbers::pi, std::numbers::pi * 0.99, 200, [](double phi) { return 1 + std::cos(3 * phi); },
        [](double phi) { return 3 * std::sin(3 * phi); });
    return {{torsion.x}, {torsion.energy}, {torsion.force}, 1024};
}

// Pair terms
ATV_COMPONENT("pair.lj-expand", kLattice, backend::PairLJExpand{1, 1, 0.1, 2.5});
ATV_COMPONENT("pair.mie-cut", kLattice, backend::PairMieCut{1, 1, 14, 7, 2.5});
ATV_COMPONENT("pair.table", kNoGradientLattice, tabulated_pair());

// Bonded terms
ATV_COMPONENT("bond.morse", kLattice, backend::BondMorse{{10.}, {2.}, {1.}});
ATV_COMPONENT("bond.fene-expand", kLattice, backend::BondFeneExpand{{30.}, {1.5}, {1.}, {1.}, {0.1}});
ATV_COMPONENT("bond.table", kNoGradientLattice, tabulated_bond());
ATV_COMPONENT("angle.harmonic", kChains, backend::AngleHarmonic{{5.}, {1.8}});
ATV_COMPONENT("angle.charmm", kChains, backend::AngleCharmm{{5.}, {1.8}, {2.}, {1.6}});
ATV_COMPONENT("angle.cosine-squared", kChains, backend::AngleCosineSquared{{5.}, {1.8}});
ATV_COMPONENT("angle.fourier", kChains, backend::AngleFourier{{5.}, {1.}, {0.5}, {0.2}});
ATV_COMPONENT("dihedral.multi-harmonic", kChains, backend::DihedralMultiHarmonic{{{1., -1., 0.5, 0.2, 0.1}}});
ATV_COMPONENT("dihedral.table", kNoGradientChains, tabulated_dihedral());

// Barostats
ATV_COMPONENT("barostat.berendsen", kLiquid, backend::md::Barostat{1.0, 1.0, 0.002});

#ifdef ATV_HAS_PATH
// atv_perf run --case component.bias.abf-cpu --size 36 --steps 100 --threads 1 --warmup 1 --repeats 5
// 46,656 LJ atoms, density 0.8, cutoff 2.5, skin 0.3, dt 0.002. AMD EPYC 9655, best of five on one thread.
// ABF took 0.340 ms per 100 steps and Python MD.run took 0.7295 s. The radial shell law has no timed executable.
ATV_COMPONENT("bias.abf", kLiquid, backend::bias::ABF{backend::bias::DistanceCV{1, 2}, 0.5, 8.5, 80, 1, 10});
#endif

// Forces, fields and walls on top of a force field
ATV_COMPONENT("fix.aveforce", kLiquid, backend::md::FixAveForce{std::nullopt, std::nullopt, 0.});
ATV_COMPONENT("fix.setforce", kLiquid, backend::md::FixSetForce{std::nullopt, std::nullopt, 0.});
ATV_COMPONENT("fix.lineforce", kLiquid, backend::md::FixLineForce{0, 0, 1});
ATV_COMPONENT("fix.planeforce", kLiquid, backend::md::FixPlaneForce{0, 0, 1});
ATV_COMPONENT("fix.gravity", kLiquid, backend::md::FixGravity{0.1, 0, 0, -1});
ATV_COMPONENT("fix.viscous", kTypedLiquid, backend::md::FixViscous{0.5});
ATV_COMPONENT("fix.spring-self", kLiquid, backend::md::FixSpringSelf{1.0});
ATV_COMPONENT("fix.smd-cvel", kLiquid, backend::md::FixSmdCvel{1.0, 0.01, {10., 10., 10.}});
ATV_COMPONENT("fix.efield", kLattice, backend::md::FixOscillatingEfield{0.1, 0, 0, 1.0, 1e-5});
ATV_COMPONENT("fix.dfield", kLattice, backend::md::FixDfield{0, 0, 0.1});
ATV_COMPONENT("wall.lj", kLiquid, backend::md::FixWallLJ93{0, -1, -1.0, 1, 1, 2.5});
ATV_COMPONENT("wall.morse", kLiquid, backend::md::FixWallMorse{0, -1, -1.0, 1, 2, 1, 2.5});
ATV_COMPONENT("wall.reflect", kOpenLiquid, backend::md::FixWallReflect{0, -1, 0.1});

// Optimizers
ATV_COMPONENT("optimizer.cg-fletcher-reeves", kCrystal,
              backend::minimizer::CG{0.01, ATV::minimizer::CGFormula::FletcherReeves});
ATV_COMPONENT("optimizer.steepest-descent", kCrystal, backend::minimizer::SteepestDescent{1e-4, 0.05});

#ifdef ATV_HAS_KSPACE
// Long-range Coulomb terms
ATV_COMPONENT("kspace.ewald", kIonic, backend::KSpaceEwald{::atv_perf::component::kSplitting, 1e-4});
ATV_COMPONENT("kspace.pme", kNoGradientIonic, backend::KSpacePME{::atv_perf::component::kSplitting, 0.8, 6});
ATV_COMPONENT("kspace.pppm", kNoGradientIonic, backend::KSpacePPPM{::atv_perf::component::kSplitting, 0.8, 5});
ATV_COMPONENT("kspace.fmm", kNoGradientIonic, backend::PeriodicFMM{});
#endif

using namespace atv_perf;
using namespace atv_perf::component;

// atv_perf run --case component.angle.mwlc-cpu --size 36 --steps 200 --threads 1 --warmup 1 --repeats 1 --json -
// 46,656 atoms at density 0.8, 23,328 alternating angles, periodic chains. LJ cutoff 2.5, skin 0.3.
// Five alternating trials on AMD EPYC 9655, one thread each. Best component time 0.245272 s
// vs LAMMPS 22 Jul 2025 Update 4 Bond 0.31849 s (mwlc only, thermo 1, dt 1e-5, run 200 twice).
// Same melt and CPU, one shared core, best of five alternating warmed calls including neighbor setup.
// Python Evaluate.run(frame) with shifted LJ and MWLC took 25.24 ms vs 28.34 ms for the same LAMMPS run 0.
ATV_PERF_CASE(s, {"component.angle.mwlc-cpu", Backend::cpu, Scope::kernel, "Meltable chain bending", {"default"}})
{
    const auto mixed = [](int side) {
        auto frame = chains(side);
        // Translate by half a lattice spacing so chains straddle all three periodic faces.
        const double shift = 0.5 * frame.box.lengths()[0] / side;
        int axis = 0;
        for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
        {
            for (auto& q : values(frame, key))
                q = frame.box.wrap_axis(q - shift, axis);
            ++axis;
        }
        const auto count = frame.span(kAtom_num_angle);
        auto types = frame.span(kAtom_angle_type);
        int index = 0;
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            for (int j = 0; j < count[i]; ++j)
                types(i, j) = index++ % 2;
        }
        return frame;
    };
    const auto bend = [] { return cpu::AngleWormLikeChain{{5., 2.7}, {0.8, 1.3}, {4.2, 0.6}, {1., 1.7}}; };
    check_gradient<Cpu>(s, {mixed, 36, 200, kChains.dt}, bend);

    auto frame = mixed(s.size(36));
    auto angle = bend();
    Cpu::PairLJCut pair(1., 1., kLjCutoff);
    pair.set_special_bonds(1., 1., 1.);
    Cpu::MD md;
    md.set_units("lj");
    md.set_neighbor(Cpu::NeighborList{kLjCutoff, kSkin});
    md.set_evaluator_ref(pair);
    md.set_evaluator_ref(angle);
    md.set_integrator(Cpu::VelocityVerlet{kChains.dt});
    Timer timer(s, md, angle, frame, s.steps(200));
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("angle_energy", frame.meta.get(kEnergyAngle), "eps");
    s.check_invariant("nonfinite", count_nonfinite(frame), 0, "count", "finite positions and velocities");
}

ATV_COMPONENT("wall.region", kPore,
              backend::md::FixWallRegion{{pore_center, pore_center, 0}, 20 * pore_spacing, "in", 10, 1, 2});

// The full Verlet call includes neighbor construction and shifted LJ forces.
// Keep that timing separate from the wall-only component clock.
ATV_PERF_CASE(s, {"md.wall-region-cpu", Backend::cpu, Scope::warm_e2e, "LJ fluid in a cylindrical pore", {"default"}})
{
    const auto start = pore(s.size(kPore.side));
    auto frame = start;
    ATV::cpu::md::FixWallRegion wall({pore_center, pore_center, 0}, 20 * pore_spacing, "in", 10, 1, 2);
    Cpu::MD md;
    mount<Cpu>(md, wall, kPore.dt);
    Timer timer(s, md, frame, s.steps(kPore.steps));
    timer.set_reset([&] { frame = start; });
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("wall_energy", wall.last_energy(), "eps");
    s.metric("energy", frame.meta.get(ATV::kEnergy), "eps");
    s.check_invariant("nonfinite", count_nonfinite(frame), 0, "count", "finite positions and velocities");
}
} // namespace
