/// @brief Gaussian interactions in a three-type liquid.
#include "../case_cpu.h"
#include "atomiverse/cpu/potentials/pair_gauss.h"
#include "sdk_liquid.h"

namespace
{
// 46,656 atoms, density 0.8, skin 0.3, one thread on AMD EPYC 9655.
// atv_perf run --case component.pair.gauss-cpu --size 36 --steps 100 --threads 1 --repeats 1
// Best of five alternating warmed samples, 2.10182 s here and 2.5629 s for
// LAMMPS 20250722 pair time (gauss, NVE, dt 0.002, run 100 after 100 warm-up steps).
ATV_COMPONENT("pair.gauss", kSdkLiquid,
              backend::PairGauss{{{{0, 0}, {1.7, 0.49}},
                                  {{0, 1}, {1.1, 0.72, 2.7}},
                                  {{0, 2}, {-1.2, 1.1, 2.8}},
                                  {{1, 1}, {-0.85, 1.21, 2.5}},
                                  {{1, 2}, {0.9, 0.91, 2.9}},
                                  {{2, 2}, {-1.4, 0.81}}},
                                 3.0});
} // namespace
