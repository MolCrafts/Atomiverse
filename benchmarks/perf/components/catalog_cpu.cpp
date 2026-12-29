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
#include "atomiverse/cpu/potentials/pair_coul_soft.h"
#include "atomiverse/cpu/potentials/pair_damped_coulomb.h"
#include "atomiverse/cpu/potentials/pair_dpd.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"
#include "atomiverse/cpu/potentials/pair_morse.h"
#include "atomiverse/cpu/potentials/pair_sdk.h"
#include "atomiverse/cpu/potentials/pair_wca.h"
#include "atomiverse/cpu/potentials/pair_yukawa.h"

#define ATV_COMPONENT_BACKEND Cpu
#define ATV_COMPONENT_NAMESPACE cpu
#define ATV_COMPONENT_SUFFIX "-cpu"
#include "catalog.h"

namespace atv_perf::component
{
constexpr Workload kSdkLiquid{[](int side) {
                                  auto frame = liquid(side);
                                  auto types = values(frame, kAtom_type);
                                  for (int i = 0; i < frame.nlocal(); ++i)
                                      types[i] = i % 3;
                                  return frame;
                              },
                              36, 100, 0.002};
} // namespace atv_perf::component

namespace
{
ATV_COMPONENT("pair.sdk", kSdkLiquid,
              backend::PairSDK{{{{0, 0}, {"lj9_6", 0.85, 1.00}},
                                {{0, 1}, {"lj12_4", 1.10, 0.97}},
                                {{0, 2}, {"lj12_5", 0.93, 1.04}},
                                {{1, 1}, {"lj12_6", 1.20, 1.01}},
                                {{1, 2}, {"lj12_6", 0.78, 0.96}},
                                {{2, 2}, {"lj12_4", 1.03, 0.99}}},
                               2.5});
} // namespace
