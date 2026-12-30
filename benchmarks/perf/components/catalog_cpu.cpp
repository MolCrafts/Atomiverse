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
#include "atomiverse/cpu/potentials/angle_cosine_buck6d.h"
#include "atomiverse/cpu/potentials/angle_cosine_shift.h"
#include "atomiverse/cpu/potentials/angle_cosine_squared.h"
#include "atomiverse/cpu/potentials/angle_fourier.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/angle_mwlc.h"
#include "atomiverse/cpu/potentials/bond_fene.h"
#include "atomiverse/cpu/potentials/bond_fene_expand.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/bond_morse.h"
#include "atomiverse/cpu/potentials/bond_squared_distance.h"
#include "atomiverse/cpu/potentials/bond_table.h"
#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_table.h"
#include "atomiverse/cpu/potentials/pair_buck.h"
#include "atomiverse/cpu/potentials/pair_coul_slater_cut.h"
#include "atomiverse/cpu/potentials/pair_coul_soft.h"
#include "atomiverse/cpu/potentials/pair_damped_coulomb.h"
#include "atomiverse/cpu/potentials/pair_dpd.h"
#include "atomiverse/cpu/potentials/pair_e3b.h"
#include "atomiverse/cpu/potentials/pair_gauss.h"
#include "atomiverse/cpu/potentials/pair_lj_cubic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_soft.h"
#include "atomiverse/cpu/potentials/pair_lj_dipole_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_expand.h"
#include "atomiverse/cpu/potentials/pair_lj_pirani.h"
#include "atomiverse/cpu/potentials/pair_lj_smooth.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"
#include "atomiverse/cpu/potentials/pair_mie_cut.h"
#include "atomiverse/cpu/potentials/pair_morse.h"
#include "atomiverse/cpu/potentials/pair_sdk.h"
#include "atomiverse/cpu/potentials/pair_table.h"
#include "atomiverse/cpu/potentials/pair_wca.h"
#include "atomiverse/cpu/potentials/pair_yukawa.h"
#ifdef ATV_HAS_CLASS2
#include "atomiverse/cpu/potentials/class2/pair_lj_class2_soft.h"
#endif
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

namespace atv_perf::component
{
namespace
{
#ifdef ATV_HAS_KSPACE
constexpr Workload kStaggeredIons{[](int side) {
                                      auto frame = crystal(side);
                                      auto charges = values(frame, kAtom_charge);
                                      for (int i = 0; i < frame.nlocal(); ++i)
                                          charges[i] = i % 2 ? -1 : 1;
                                      return frame;
                                  },
                                  36, 10, 1e-5, false};
#endif
constexpr Workload kDipolarLiquid{[](int side) {
                                      auto frame = liquid(side);
                                      for (auto key : cpu::kPointMoments)
                                          frame.block("atoms").insert(key.key, cpu::kMomentColumn);
                                      auto q = values(frame, kAtom_charge);
                                      auto x = values(frame, cpu::kPointMoments[0]);
                                      auto y = values(frame, cpu::kPointMoments[1]);
                                      auto z = values(frame, cpu::kPointMoments[2]);
                                      for (int i = 0; i < frame.nlocal(); ++i)
                                      {
                                          q[i] = i % 2 ? -.25 : .25;
                                          x[i] = i % 2 ? -.1 : .12;
                                          y[i] = i % 2 ? .18 : -.09;
                                          z[i] = i % 2 ? .07 : .2;
                                      }
                                      return frame;
                                  },
                                  36, 10, 0.002};
constexpr Workload kChargedLiquid{[](int side) {
                                      auto frame = liquid(side);
                                      for (int i = 0; i < frame.nlocal(); ++i)
                                      {
                                          frame.span(kAtom_type)[i] = i % 2;
                                          frame.span(kAtom_charge)[i] = i % 2 ? -0.75 : 0.75;
                                      }
                                      return frame;
                                  },
                                  36, 100, 0.002};
} // namespace
constexpr Workload kSdkLiquid{[](int side) {
                                  auto frame = liquid(side);
                                  auto types = values(frame, kAtom_type);
                                  for (int i = 0; i < frame.nlocal(); ++i)
                                      types[i] = i % 3;
                                  return frame;
                              },
                              36, 100, 0.002};
} // namespace atv_perf::component

namespace atv_perf::component
{
namespace
{
// Zero-based contiguous O,H,H tags. Vary the orientation and offset to
// sample the switch without placing oxygen pairs on the sharp cutoff.
cpu::Frame water_lattice(int side)
{
    if (side < 5 || side > 894)
        throw UsageError("water needs --size in [5, 894]");
    constexpr double spacing = 3.104;
    const int count = side * side * side;
    cpu::Frame frame(3 * count);
    frame.box = cpu::Box::cubic(side * spacing);
    for (int i = 0; i < count; ++i)
    {
        const double angle = 2.4 * i;
        const double x = (i % side + .5) * spacing + .05 * std::sin(angle);
        const double y = (i / side % side + .5) * spacing + .05 * std::cos(angle);
        const int layer = i / side / side;
        const double z = (layer + .5) * spacing;
        for (int h = 0; h < 3; ++h)
        {
            const int row = 3 * i + h;
            const double length = h == 0 ? 0 : .9572;
            const double theta = angle + (h == 2 ? 104.52 * std::numbers::pi / 180 : 0);
            frame.span(kAtom_tag)[row] = row;
            frame.span(kAtom_type)[row] = h == 0 ? 1 : 2;
            frame.span(kAtom_mass)[row] = h == 0 ? 15.9994 : 1.008;
            frame.span(kAtom_x)[row] = x + length * std::cos(theta);
            frame.span(kAtom_y)[row] = y + length * std::sin(theta);
            frame.span(kAtom_z)[row] = z;
            frame.span(kAtom_vx)[row] = frame.span(kAtom_vy)[row] = frame.span(kAtom_vz)[row] = 0;
        }
    }
    frame.rebuild_tag_index(0, frame.nlocal());
    return frame;
}
constexpr Workload kWater{water_lattice, 25, 10, 1e-5};
} // namespace
} // namespace atv_perf::component

namespace atv_perf::component
{
// Periodic dimers at density 0.8 with a reproducible distortion and one
// solute site in seven. The remaining solvent pairs stay fully coupled.
constexpr Workload kSoftDimers{[](int side) {
                                   auto frame = lattice(side);
                                   const double spacing = std::cbrt(1.0 / 0.8);
                                   for (int i = 0; i < frame.nlocal(); ++i)
                                   {
                                       const int layer = i / side / side;
                                       frame.span(kAtom_type)[i] = i % 7 != 0;
                                       frame.span(kAtom_x)[i] =
                                           0.25 + (i % side) * spacing + 0.02 * std::sin(1.7 * (i + 1));
                                       frame.span(kAtom_y)[i] =
                                           0.25 + (i / side % side) * spacing + 0.02 * std::sin(1.1 * (i + 1));
                                       frame.span(kAtom_z)[i] = 0.25 + layer * spacing + 0.02 * std::sin(2.3 * (i + 1));
                                   }
                                   return frame;
                               },
                               36, 20, 1e-5};
} // namespace atv_perf::component

namespace atv_perf::component
{
constexpr Workload kBuck6DChains{[](int side) {
                                     auto frame = chains(side);
                                     const double spacing = frame.box.lengths()[0] / side;
                                     const auto count = frame.span(kAtom_num_angle);
                                     auto types = frame.span(kAtom_angle_type);
                                     for (int i = 0; i < frame.nlocal(); ++i)
                                     {
                                         frame.span(kAtom_type)[i] = i % 2;
                                         for (int j = 0; j < count[i]; ++j)
                                             types(i, j) = i / side % 2;
                                         // A reproducible distortion, translated across each periodic face.
                                         int stride = 1;
                                         int axis = 0;
                                         for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
                                         {
                                             const double q =
                                                 (i / stride % side - 0.25) * spacing + 0.02 * std::sin(3. * i + axis);
                                             frame.span(key)[i] = frame.box.wrap_axis(q, axis);
                                             stride *= side;
                                             ++axis;
                                         }
                                     }
                                     return frame;
                                 },
                                 36, 100, kChains.dt};
} // namespace atv_perf::component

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
// 46,656 atoms, density 0.8, skin 0.3, one thread on AMD EPYC 9655.
// atv_perf run --case component.pair.gauss-cpu --size 36 --steps 100 --threads 1 --repeats 1
// Best of five alternating warmed samples, 2.10182 s here and 2.5629 s for
// LAMMPS 20250722 pair time (gauss, NVE, dt 0.002, run 100 after 100 warm-up steps).
ATV_COMPONENT("pair.gauss", kSdkLiquid,
              backend::PairGauss{{{{0, 0}, {1.7, 0.49}},
                                  {{0, 1}, {1.1, 0.72, 2.7}},
                                  {{0, 2}, {-1.2, 1.1, 2.8}},
                                  {{1, 1}, {-0.85, 1.21, 2.5}},
                                  {{1, 2}, {0.9, 0.91, 2.9}},
                                  {{2, 2}, {-1.4, 0.81}}},
                                 3.0});
// AMD EPYC 9655, one thread each on the same core, b64ea95eb and LAMMPS 2025-07-22 update 4, E3B 2015.
// atv_perf run --case component.pair.e3b-cpu --threads 1 --steps 10 --repeats 5
// 46,875 atoms, five alternating batches, component 0.317224 s vs run 10 Pair 0.380470 s (1.20x faster than LAMMPS).
// Python Evaluate.run vs run 0 post no, 48,330 atoms, 3x3x2 OpenMM 8.6.1 TIP3P boxes at 0.997 g/cm³,
// skin 1.2 Å, best of five alternating calls 0.086470 s vs 0.151616 s (1.75x faster than LAMMPS).
ATV_COMPONENT("pair.e3b", kWater,
              backend::PairE3B{1, 2, 150 / 4.184, -1005 / 4.184, 1880 / 4.184, 453000 / 4.184, 1.907, 4.872, 5., 5.2,
                               5.2, .966772});
// Compare the pair timer with the Pair line of a one-thread NVE run (dt 0.002, skin 0.3).
// Use the same thermal velocities, alternating charges and 36³ starting lattice at density 0.8.
ATV_COMPONENT("pair.coul-slater-cut", kChargedLiquid, backend::PairCoulSlaterCut{0.8, 3});
#ifdef ATV_HAS_CLASS2
ATV_COMPONENT("pair.lj-class2-soft", kLiquid, backend::PairLJClass2Soft{1, 1, 3, 0.5, 2, 0.375});
#endif
// atv_perf run --case component.pair.lj-cubic-cpu --size 36 --steps 100 --threads 1
// Three-type liquid, 46,656 atoms at density 0.8. Best of five alternating samples after 100 warm-up steps.
// AMD EPYC 9655, 100 launches, one thread each. Component 0.652673 s, LAMMPS 2025.7.22.4.0 Pair 0.86076 s.
// Warm Python MD 0.780260 s, reference loop 1.05127 s with energy and pressure every step.
ATV_COMPONENT("pair.lj-cubic", kSdkLiquid,
              backend::PairLJCubic{{{0, 0, 0.85, 1.0}, {1, 1, 1.2, 1.01}, {2, 2, 1.03, 0.99}, {0, 2, 0.93, 1.04}}});
// atv_perf run --case component.pair.lj-cut-soft-cpu --threads 1 --repeats 1
// 46,656 atoms, cutoff 2.5, skin 0.3. Pair energy, forces and virial every step.
// Best of five alternating 20-step samples after 20 warm-up steps each on one AMD EPYC 9655 thread.
// Atomiverse 0.199804 s, LAMMPS 22 Jul 2025 update 4 (lj/cut/soft, Pair timer) 0.255050 s.
ATV_COMPONENT("pair.lj-cut-soft", kSoftDimers,
              backend::PairLJCutSoft{
                  {{{0, 0}, {0.85, 0.96, 0.31}}, {{0, 1}, {1.13, 1.04, 0.62}}, {{1, 1}, {0.92, 1.01, 1}}},
                  2.5,
                  0.5,
                  2,
                  true,
                  {0.25, 0.35, 0.6}});
// atv_perf run --case component.pair.lj-dipole-cut-cpu --size 36 --steps 10 --threads 1 --repeats 1
// Best of five alternating trials on AMD EPYC 9655, one thread each, 46,656 sites at density 0.8.
// Ten NVE steps after ten warm-up steps, dt 0.002, skin 0.3, thermo every step. Pair time was
// 0.322463 s here and 1.0819 s in LAMMPS 22 Jul 2025 Update 4 (one-minute load 208–235).
// On one core with the same cutoffs and a common liquid snapshot after 320 steps at dt 0.003, Python
// Evaluate.run(frame) took 0.0972765 s and run 0 took 0.279397 s including setup (load 131).
ATV_COMPONENT("pair.lj-dipole-cut", kDipolarLiquid, backend::PairLJDipoleCut{{{0, 0, 1, 1}}, 2.5, 3.4});
ATV_COMPONENT("pair.lj-expand", kLattice, backend::PairLJExpand{1, 1, 0.1, 2.5});
// atv_perf run --case component.pair.lj-pirani-cpu --size 36 --threads 1
// AMD EPYC 9655, 46,656 sites, density 0.8, 100 Verlet steps, one thread each.
// Best of five alternating sessions vs LAMMPS 22 Jul 2025 update 4 (lj/pirani, thermo 1, step pe).
// Component vs Pair 1.33846 s vs 7.6384 s. Python MD vs Loop 1.64598 s vs 9.1502 s.
ATV_COMPONENT("pair.lj-pirani", kLattice, backend::PairLJPirani{4, 8, 6, 1.12, 1, 2.5});
// atv_perf run --case component.pair.lj-smooth-cpu --size 36 --threads 1
// Single-type lattice, 46,656 atoms at density 0.8. Best of five alternating trials on AMD EPYC 9655,
// one thread each. For 100 MD steps the pair component took 0.626751 s here and 1.347 s in
// LAMMPS 22 Jul 2025 Update 4 (Pair, thermo every step).
// Separate two-type liquid, same size, density, hardware, threads and trials, 604,111 cross pairs.
// With uniform coefficients, radii 2 and 2.5 and skin 0.3, Python Evaluate.run(frame) took 0.026536 s
// and LAMMPS run 0 took 0.078178 s including neighbor setup. One-minute load averaged 140.
ATV_COMPONENT("pair.lj-smooth", kLattice, backend::PairLJSmooth{1, 1, 2.0, 2.5, true});
ATV_COMPONENT("pair.mie-cut", kLattice, backend::PairMieCut{1, 1, 14, 7, 2.5});
ATV_COMPONENT("pair.sdk", kSdkLiquid,
              backend::PairSDK{{{{0, 0}, {"lj9_6", 0.85, 1.00}},
                                {{0, 1}, {"lj12_4", 1.10, 0.97}},
                                {{0, 2}, {"lj12_5", 0.93, 1.04}},
                                {{1, 1}, {"lj12_6", 1.20, 1.01}},
                                {{1, 2}, {"lj12_6", 0.78, 0.96}},
                                {{2, 2}, {"lj12_4", 1.03, 0.99}}},
                               2.5});
ATV_COMPONENT("pair.table", kNoGradientLattice, tabulated_pair());

// Bonded terms
ATV_COMPONENT("bond.morse", kLattice, backend::BondMorse{{10.}, {2.}, {1.}});
ATV_COMPONENT("bond.fene-expand", kLattice, backend::BondFeneExpand{{30.}, {1.5}, {1.}, {1.}, {0.1}});
ATV_COMPONENT("bond.squared-distance", kLattice, backend::BondSquaredDistance{{2.0}, {1.0}});
ATV_COMPONENT("bond.table", kNoGradientLattice, tabulated_bond());
ATV_COMPONENT("angle.harmonic", kChains, backend::AngleHarmonic{{5.}, {1.8}});
ATV_COMPONENT("angle.charmm", kChains, backend::AngleCharmm{{5.}, {1.8}, {2.}, {1.6}});
// atv_perf run --case component.angle.cosine-shift-cpu --size 36 --steps 600 --threads 1 --warmup 1 --repeats 5
// 46,656 atoms, 23,328 bends. Five alternating groups of five on one AMD EPYC 9655 thread.
// Best times were 0.185119 s here and 0.2389 s for LAMMPS 22 Jul 2025 Update 4 (Bond timer, only angles active).
ATV_COMPONENT("angle.cosine-shift", kChains, backend::AngleCosineShift{{5.}, {107 * std::numbers::pi / 180}});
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
// atv_perf run --case component.kspace.pppm-stagger-cpu --size 36 --threads 1 --warmup 1 --repeats 5
// 46,656 alternating ions at density 0.8, order 5, 50³ grid, alpha 0.9, cutoff 3.5, skin 0.3.
// AMD EPYC 9655, one thread, 10 warm-up + 10 NVE steps (dt 1e-5), best of five alternating trials.
// Staggered PPPM took 0.222672 s here and 0.296050 s in LAMMPS 22 Jul 2025 Update 4
// (pppm/stagger ik, KISS FFT, pair_modify table 0). Python MD measured 0.229401 s for PPPM.
ATV_COMPONENT("kspace.pppm-stagger", kStaggeredIons,
              backend::KSpacePPPM{::atv_perf::component::kSplitting, 0.8, 5, std::nullopt, std::nullopt, true});
ATV_COMPONENT("kspace.fmm", kNoGradientIonic, backend::PeriodicFMM{});
#endif

using namespace atv_perf;
using namespace atv_perf::component;

// atv_perf run --case component.angle.cosine-buck6d-cpu --size 36 --steps 100 --threads 1 --warmup 1 --repeats 5
// 46,656 atoms, 23,328 mixed periodic angles, density 0.8, cutoff 2.5, skin 0.3. AMD EPYC 9655, one thread.
// Five alternating batches, best 100-step component time 0.119267 s vs LAMMPS 22 Jul 2025 Update 4 Bond
// 0.118490 s (cosine/buck6d, pair_modify compute no, NVE, dt 1e-5, thermo 1). Five warmed alternating
// whole calls including list builds gave 16.98 ms for Python Evaluate.run(frame) vs 18.22 ms for run 0.
ATV_COMPONENT("angle.cosine-buck6d", kBuck6DChains,
              backend::AngleCosineBuck6D{{2.75, 1.5},
                                         {3, 2},
                                         {37 * std::numbers::pi / 180, 0.},
                                         {{{0, 0}, {71, 2.1, 5, 2, 2.5}},
                                          {{0, 1}, {1030, 3.061, 457.179, 4.521, 2.5}},
                                          {{1, 1}, {71, 2.1, 5, 2, 2.5}}}});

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
