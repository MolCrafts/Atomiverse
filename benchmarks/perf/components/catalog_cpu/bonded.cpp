/// @brief Bond, angle, dihedral and improper terms.
#include "../case_cpu.h"
#include "atomiverse/cpu/potentials/angle_charmm.h"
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
#include "atomiverse/cpu/potentials/improper_cosine_squared.h"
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

// The outer bonds point along x and back across the next row, near 135 degrees.
constexpr Workload kImpropers{[](int side) {
                                  auto frame = lattice(side);
                                  for (int i = 0; i < frame.nlocal(); ++i)
                                  {
                                      if (i % side < side - 2 && i / side % side < side - 1)
                                          frame.add_improper(i, i + 1, i + 2, i + side + 1, 0);
                                  }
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
ATV_COMPONENT("improper.cosine-squared", kImpropers, backend::ImproperCosineSquared{{2.}, {0.}});
} // namespace
} // namespace atv_perf::component
