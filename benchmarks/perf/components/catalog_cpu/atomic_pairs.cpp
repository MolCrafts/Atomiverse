/// @brief Pair terms on lattices and liquids.
#include "../case_cpu.h"
#include "atomiverse/cpu/potentials/pair_coul_slater_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_cubic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_soft.h"
#include "atomiverse/cpu/potentials/pair_lj_dipole_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_expand.h"
#include "atomiverse/cpu/potentials/pair_lj_pirani.h"
#include "atomiverse/cpu/potentials/pair_lj_sf_dipole_sf.h"
#include "atomiverse/cpu/potentials/pair_lj_smooth.h"
#include "atomiverse/cpu/potentials/pair_mie_cut.h"
#include "atomiverse/cpu/potentials/pair_sdk.h"
#include "atomiverse/cpu/potentials/pair_table.h"
#ifdef ATV_HAS_CLASS2
#include "atomiverse/cpu/potentials/class2/pair_lj_class2_soft.h"
#endif
#include "samples.h"
#include "sdk_liquid.h"
#include <cmath>

namespace atv_perf::component
{
namespace
{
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
} // namespace
} // namespace atv_perf::component

namespace
{
using namespace ATV;

cpu::PairTable tabulated_pair()
{
    const Samples lj(
        0.8, 2.5, 2000, [](double r) { return 4 * (std::pow(r, -12) - std::pow(r, -6)); },
        [](double r) { return 24 * (2 * std::pow(r, -13) - std::pow(r, -7)); });
    return {lj.x, lj.energy, lj.force, 4096};
}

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
// 0.404247 s here and 1.5607 s in LAMMPS 22 Jul 2025 Update 4 (one-minute load 128–148).
// On one core with the same cutoffs and a common 48,668-site liquid after 125 steps at dt 0.003, Python
// Evaluate.run(frame) took 0.0481358 s and run 0 took 0.260297 s including setup (load 111).
ATV_COMPONENT("pair.lj-dipole-cut", kDipolarLiquid, backend::PairLJDipoleCut{{{0, 0, 1, 1}}, 2.5, 3.4});
// atv_perf run --case component.pair.lj-sf-dipole-sf-cpu --size 36 --steps 10 --threads 1 --warmup 1 --repeats 1
// AMD EPYC 9655, one thread each, best of five alternating trials vs LAMMPS 22 Jul 2025 Update 4.
// Density 0.8, skin 0.3, L=2.5, C=3. Ten NVE steps after ten warm-up steps, dt 0.002, thermo 1.
// 46,656 sites, component vs Pair 0.284415 s vs 1.2832 s (one-minute load 146–160).
// Python Evaluate.run(frame) vs run 0 on a common 48,668-site liquid after 125 steps at dt 0.003
// took 0.0434068 s vs 0.231478 s with forces, torques and all six virials (load 167).
ATV_COMPONENT("pair.lj-sf-dipole-sf", kDipolarLiquid, backend::PairLJSFDipoleSF{{{0, 0, 1, 1}}, 2.5, 3.0});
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
} // namespace
