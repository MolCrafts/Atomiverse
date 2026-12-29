/// @file benchmarks/perf/components/catalog_cpu.cpp
/// @brief The component cases of the CPU.
#ifdef ATV_HAS_PATH
#include "atomiverse/cpu/bias/abf.h"
#endif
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

#ifdef ATV_HAS_PATH
namespace
{
// atv_perf run --case component.bias.abf-cpu --size 36 --steps 100 --threads 1 --warmup 1 --repeats 5
// 46,656 LJ atoms, density 0.8, cutoff 2.5, skin 0.3, dt 0.002. AMD EPYC 9655, best of five on one thread.
// ABF took 0.340 ms per 100 steps and Python MD.run took 0.7295 s. The radial shell law has no timed executable.
ATV_COMPONENT("bias.abf", kLiquid, backend::bias::ABF{backend::bias::DistanceCV{1, 2}, 0.5, 8.5, 80, 1, 10});
} // namespace
#endif
