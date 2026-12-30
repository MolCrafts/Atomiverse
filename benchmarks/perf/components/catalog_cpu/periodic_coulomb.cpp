/// @brief Long-range Coulomb terms.
#include "../case_cpu.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/longrange/pme.h"
#include "atomiverse/cpu/longrange/pppm.h"
#include "atomiverse/cpu/potentials/periodic_fmm.h"
#include <optional>

namespace atv_perf::component
{
namespace
{
constexpr Workload kStaggeredIons{[](int side) {
                                      auto frame = crystal(side);
                                      auto charges = values(frame, kAtom_charge);
                                      for (int i = 0; i < frame.nlocal(); ++i)
                                          charges[i] = i % 2 ? -1 : 1;
                                      return frame;
                                  },
                                  36, 10, 1e-5, false};
} // namespace
} // namespace atv_perf::component

namespace
{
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
} // namespace
