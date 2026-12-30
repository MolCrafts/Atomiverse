/// @brief Adaptive bias along a distance.
#include "../case_cpu.h"
#include "atomiverse/cpu/bias/abf.h"

namespace
{
// atv_perf run --case component.bias.abf-cpu --size 36 --steps 100 --threads 1 --warmup 1 --repeats 5
// 46,656 LJ atoms, density 0.8, cutoff 2.5, skin 0.3, dt 0.002. AMD EPYC 9655, best of five on one thread.
// ABF took 0.340 ms per 100 steps and Python MD.run took 0.7295 s. The radial shell law has no timed executable.
ATV_COMPONENT("bias.abf", kLiquid, backend::bias::ABF{backend::bias::DistanceCV{1, 2}, 0.5, 8.5, 80, 1, 10});
} // namespace
