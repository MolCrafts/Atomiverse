/// @brief Bond, angle and dihedral terms.
#include "../case_cpu.h"
#include "atomiverse/cpu/potentials/angle_charmm.h"
#include "atomiverse/cpu/potentials/angle_cosine_buck6d.h"
#include "atomiverse/cpu/potentials/angle_cosine_shift.h"
#include "atomiverse/cpu/potentials/angle_cosine_squared.h"
#include "atomiverse/cpu/potentials/angle_dipole.h"
#include "atomiverse/cpu/potentials/angle_fourier.h"
#include "atomiverse/cpu/potentials/angle_fourier_simple.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_fene_expand.h"
#include "atomiverse/cpu/potentials/bond_morse.h"
#include "atomiverse/cpu/potentials/bond_squared_distance.h"
#include "atomiverse/cpu/potentials/bond_table.h"
#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_table.h"
#ifdef ATV_HAS_CLASS2
#include "atomiverse/cpu/potentials/class2/angle_class2.h"
#endif
#include "dipolar_liquid.h"
#include "samples.h"
#include <cmath>
#include <numbers>

namespace atv_perf::component
{
namespace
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

constexpr Workload kDipoleAngles{[](int side) {
                                     auto frame = kDipolarLiquid.make(side);
                                     frame.rebuild_tag_index(0, frame.nlocal());
                                     for_each_chain(side, [&](const auto& atom) {
                                         frame.add_angle(atom[0], atom[1], atom[2], 0);
                                         frame.add_angle(atom[1], atom[2], atom[3], 0);
                                     });
                                     return frame;
                                 },
                                 36, 100, 1e-5};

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

ATV_COMPONENT("bond.morse", kLattice, backend::BondMorse{{10.}, {2.}, {1.}});
ATV_COMPONENT("bond.fene-expand", kLattice, backend::BondFeneExpand{{30.}, {1.5}, {1.}, {1.}, {0.1}});
ATV_COMPONENT("bond.squared-distance", kLattice, backend::BondSquaredDistance{{2.0}, {1.0}});
ATV_COMPONENT("bond.table", kNoGradientLattice, tabulated_bond());
ATV_COMPONENT("angle.harmonic", kChains, backend::AngleHarmonic{{5.}, {1.8}});
ATV_COMPONENT("angle.charmm", kChains, backend::AngleCharmm{{5.}, {1.8}, {2.}, {1.6}});
#ifdef ATV_HAS_CLASS2
// atv_perf run --case component.angle.class2-p6-cpu --size 36 --steps 600 --threads 1 --warmup 1 --repeats 5
// 46,656 atoms, 23,328 bends. Five alternating groups of five on one AMD EPYC 9655 thread.
// Best times were 0.543213 s here and 0.614510 s for LAMMPS 22 Jul 2025 Update 4 (Bond timer, only angles active).
// Separate full calls on 46,656 atoms at density 0.8, 23,328 alternating bends (2,520 across periodic faces),
// shifted LJ cutoff 2.5, skin 0.3. Best of five alternating warm trials on one AMD EPYC 9655 thread:
// Python Evaluate.run(frame) including import took 10.25 ms vs 26.14 ms for LAMMPS 22 Jul 2025 Update 4 run 0.
ATV_COMPONENT("angle.class2-p6", kChains,
              backend::AngleClass2{{{0, 125 * std::numbers::pi / 180, 2.1, -0.8, 1.4, -3.9, 1.2, 1.8, 2.7, -1.3, 0.95,
                                     1.55, -2.3, 3.7}}});
#endif
// atv_perf run --case component.angle.cosine-buck6d-cpu --size 36 --steps 100 --threads 1 --warmup 1 --repeats 5
// 46,656 atoms, 23,328 mixed periodic angles, density 0.8, cutoff 2.5, skin 0.3. AMD EPYC 9655, one thread.
// Five alternating batches, best 100-step component time 0.130440 s vs LAMMPS 22 Jul 2025 Update 4 Bond
// 0.119940 s (cosine/buck6d, pair_modify compute no, NVE, dt 1e-5, thermo 1).
// Earlier whole-call measurement (5c321b45e), five warmed alternating trials including list builds:
// Python Evaluate.run(frame) took 16.98 ms vs 18.22 ms for run 0.
ATV_COMPONENT("angle.cosine-buck6d", kBuck6DChains,
              backend::AngleCosineBuck6D{{2.75, 1.5},
                                         {3, 2},
                                         {37 * std::numbers::pi / 180, 0.},
                                         {{{0, 0}, {71, 2.1, 5, 2, 2.5}},
                                          {{0, 1}, {1030, 3.061, 457.179, 4.521, 2.5}},
                                          {{1, 1}, {71, 2.1, 5, 2, 2.5}}}});

// atv_perf run --case component.angle.cosine-shift-cpu --size 36 --steps 600 --threads 1 --warmup 1 --repeats 5
// 46,656 atoms, 23,328 bends. Five alternating groups of five on one AMD EPYC 9655 thread.
// Best times were 0.185119 s here and 0.2389 s for LAMMPS 22 Jul 2025 Update 4 (Bond timer, only angles active).
ATV_COMPONENT("angle.cosine-shift", kChains, backend::AngleCosineShift{{5.}, {107 * std::numbers::pi / 180}});
ATV_COMPONENT("angle.cosine-squared", kChains, backend::AngleCosineSquared{{5.}, {1.8}});
// atv_perf run --case component.angle.dipole-cpu --size 36 --steps 100 --threads 4 --warmup 1 --repeats 1
// AMD EPYC 9655, 46656 sites, 23328 angles, dt 1e-5. Best of five alternating warmed trials.
// Four threads: 0.0104273 s vs LAMMPS 22 Jul 2025 Update 4 Bond 0.028228 s (-sf omp -pk omp 4, zero 2.5, nve).
// One thread: 0.0233029 s vs 0.047600 s without the suffix. Skin 0.3 throughout.
// Same snapshot with unshifted LJ (1,1,2.5), four threads: Evaluate.run(frame) 0.0148402 s vs run 0 0.00971726 s.
ATV_COMPONENT("angle.dipole", kDipoleAngles, backend::AngleDipole{{2.1}, {63 * std::numbers::pi / 180}});
ATV_COMPONENT("angle.fourier", kChains, backend::AngleFourier{{5.}, {1.}, {0.5}, {0.2}});
// 46,656 atoms, 23,328 bends, LJ density 0.8, cutoff 2.5, skin 0.3, Verlet dt 1e-5.
// atv_perf run --case component.angle.fourier-simple-cpu --size 36 --steps 400 --threads 1 --warmup 1 --repeats 1
// AMD EPYC 9655, best of five alternating pairs on one thread. Component 0.118137 s,
// LAMMPS 2025.7.22.4.0 cosine/periodic (25 1 5) Bond 0.185580 s. MD loops 0.305491 s and 0.314093 s.
ATV_COMPONENT("angle.fourier-simple", kChains, backend::AngleFourierSimple{{2.}, {1.}, {5.}});
ATV_COMPONENT("dihedral.multi-harmonic", kChains, backend::DihedralMultiHarmonic{{{1., -1., 0.5, 0.2, 0.1}}});
ATV_COMPONENT("dihedral.table", kNoGradientChains, tabulated_dihedral());
} // namespace
} // namespace atv_perf::component
