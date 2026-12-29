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
#include "mixed_liquid.h"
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
// For style=lj and style=coul, run
// atv_perf run --case component.pair.$style-soft-cross-cpu --size 36 --steps 10 --threads 1 --warmup 1 --repeats 1
// 46,656 sites at density 0.8, central 64 neutral in total, charges ±0.75, cutoff 2.5, skin 0.75, p=2, lambda=0.375.
// Best of five alternating runs on AMD EPYC 9655, one thread. Native LJ and Coulomb took 0.092838 and 0.196321 s.
// OpenMM 8.6.1.dev-b399af4 CPU took 1.36587 and 2.34812 s for ten energy, force and derivative calls.
//
// Python Evaluate.run(frame) sweep on AMD EPYC 9655, one busy thread, best of five alternating warmed runs.
// 50 x 40 x 25 sites at density 0.8, uniform jitter ±0.02 (PCG64 seed 1985), same solute, skin 0.3.
// The one-minute load during the combined samples was 150 to 154 on 384 logical CPUs.
// Set lambda = i/7 for i = 0..7 on mounted terms and read energy, forces and derivative at each point.
// LJ, Coulomb and both took 0.105645, 0.185080 and 0.213700 s for 50,000 sites. OpenMM 8.6.1.dev-b399af4
// CPU CustomNonbondedForce with a binary group flag took 0.828115, 1.703330 and 1.067102 s.
ATV_COMPONENT("pair.lj-soft-cross", kMixedLiquid, [] {
    backend::PairLJSoft pair{0.8, 1, 2.5, 0.5, 2, true};
    pair.set_lambda(0.375);
    return pair;
}());
ATV_COMPONENT("pair.coul-soft-cross", kMixedLiquid, [] {
    backend::PairCoulSoft pair{2.5, 0.875, 0.5, 2, true};
    pair.set_lambda(0.375);
    return pair;
}());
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
