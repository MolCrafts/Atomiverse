/// @brief Bond, angle, dihedral and improper terms.
#include "../case_cpu.h"
#include "atomiverse/cpu/potentials/angle_charmm.h"
#include "atomiverse/cpu/potentials/angle_cosine_shift.h"
#include "atomiverse/cpu/potentials/angle_cosine_squared.h"
#include "atomiverse/cpu/potentials/angle_fourier.h"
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
#include "samples.h"
#include <cmath>
#include <numbers>

namespace atv_perf::component
{
namespace
{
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
} // namespace
} // namespace atv_perf::component

namespace
{
using namespace ATV;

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
ATV_COMPONENT("angle.fourier", kChains, backend::AngleFourier{{5.}, {1.}, {0.5}, {0.2}});
ATV_COMPONENT("dihedral.multi-harmonic", kChains, backend::DihedralMultiHarmonic{{{1., -1., 0.5, 0.2, 0.1}}});
ATV_COMPONENT("dihedral.table", kNoGradientChains, tabulated_dihedral());
ATV_COMPONENT("improper.cosine-squared", kImpropers, backend::ImproperCosineSquared{{2.}, {0.}});
} // namespace
