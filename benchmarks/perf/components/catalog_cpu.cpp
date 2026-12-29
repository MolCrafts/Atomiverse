/// @file benchmarks/perf/components/catalog_cpu.cpp
/// @brief The component cases of the CPU.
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
#include "atomiverse/cpu/potentials/pair_e3b.h"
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
// AMD EPYC 9655, one thread each on the same core, b64ea95eb and LAMMPS 2025-07-22 update 4, E3B 2015.
// atv_perf run --case component.pair.e3b-cpu --threads 1 --steps 10 --repeats 5
// 46,875 atoms, five alternating batches, component 0.317224 s vs run 10 Pair 0.380470 s (1.20x faster than LAMMPS).
// Python Evaluate.run vs run 0 post no, 48,330 atoms, 3x3x2 OpenMM 8.6.1 TIP3P boxes at 0.997 g/cm³,
// skin 1.2 Å, best of five alternating calls 0.086470 s vs 0.151616 s (1.75x faster than LAMMPS).
ATV_COMPONENT("pair.e3b", kWater,
              backend::PairE3B{1, 2, 150 / 4.184, -1005 / 4.184, 1880 / 4.184, 453000 / 4.184, 1.907, 4.872, 5., 5.2,
                               5.2, .966772});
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

} // namespace
