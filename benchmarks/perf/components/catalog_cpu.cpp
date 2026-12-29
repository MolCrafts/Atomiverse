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
#include "atomiverse/cpu/potentials/pair_buck.h"
#include "atomiverse/cpu/potentials/pair_coul_slater_cut.h"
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

namespace atv_perf::component
{
namespace
{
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
ATV_COMPONENT("pair.coul-slater-cut", kChargedLiquid, backend::PairCoulSlaterCut{0.8, 3});
} // namespace
} // namespace atv_perf::component
