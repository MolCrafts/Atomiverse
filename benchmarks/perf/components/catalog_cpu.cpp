/// @file benchmarks/perf/components/catalog_cpu.cpp
/// @brief The component cases of the CPU.
#include "atomiverse/cpu/dynamics/brownian.h"
#include "atomiverse/cpu/dynamics/fix_csvr.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/dynamics/nose_hoover.h"
#include "atomiverse/cpu/dynamics/nve_limit.h"
#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/cpu/minimize/fire.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/potentials/bond_fene.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/bond_squared_distance.h"
#include "atomiverse/cpu/potentials/pair_buck.h"
#include "atomiverse/cpu/potentials/pair_coul_soft.h"
#include "atomiverse/cpu/potentials/pair_damped_coulomb.h"
#include "atomiverse/cpu/potentials/pair_dpd.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"
#include "atomiverse/cpu/potentials/pair_morse.h"
#include "atomiverse/cpu/potentials/pair_wca.h"
#include "atomiverse/cpu/potentials/pair_yukawa.h"

#define ATV_COMPONENT_BACKEND Cpu
#define ATV_COMPONENT_NAMESPACE cpu
#define ATV_COMPONENT_SUFFIX "-cpu"
#include "catalog.h"

namespace
{
// The native case times the dimer component in MD. Separate Python single-point comparison on 46,656 atoms
// (729 periodic 64-bead chains, density 0.8, K={2,3.5}, r0={0.95,1.1}, cutoff 2.5, skin 0.3, reduced units).
// Best of five warm alternating calls on one AMD EPYC 9655 thread, Evaluate.run(frame) 11.860 ms,
// LAMMPS 22 Jul 2025 Update 4 (bond_style gromos, pair_style zero, run 0 pre yes post no) 35.664 ms.
ATV_COMPONENT("bond.squared-distance", kLattice, backend::BondSquaredDistance{{2.0}, {1.0}});
} // namespace
