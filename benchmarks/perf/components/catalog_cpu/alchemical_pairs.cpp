/// @brief Cross-group soft-core pair terms.
#include "../case_cpu.h"
#include "../mixed_liquid.h"
#include "atomiverse/cpu/potentials/pair_coul_soft.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"

namespace
{
// For style=lj and style=coul, run
// atv_perf run --case component.pair.$style-soft-cross-cpu --size 36 --steps 10 --threads 1 --warmup 1 --repeats 1
// 46,656 sites at density 0.8, central 64 neutral in total, charges ±0.75, cutoff 2.5, skin 0.75, p=2, lambda=0.375.
// Best of five alternating runs on AMD EPYC 9655, one thread. Native LJ and Coulomb took 0.092838 and 0.196321 s.
// OpenMM 8.6.1.dev-b399af4 CPU took 1.36587 and 2.34812 s for ten energy, force and derivative calls.
//
// Python Evaluate.run(frame) sweep on AMD EPYC 9655, one busy thread, best of five alternating warmed runs.
// 50 x 40 x 25 sites at density 0.8, uniform jitter ±0.02 (PCG64 seed 1985), same solute, skin 0.3.
// The one-minute load during the combined samples was 150 to 154 on 384 logical CPUs.
// Set lambda = i/7 for i = 0..7 on mounted terms and read energy, forces and derivative at each point.
// LJ, Coulomb and both took 0.105645, 0.185080 and 0.213700 s for 50,000 sites. OpenMM 8.6.1.dev-b399af4
// CPU CustomNonbondedForce with a binary group flag took 0.828115, 1.703330 and 1.067102 s.
ATV_COMPONENT("pair.lj-soft-cross", kMixedLiquid, [] {
    backend::PairLJSoft pair{0.8, 1, 2.5, 0.5, 2, true};
    pair.set_lambda(0.375);
    return pair;
}());
ATV_COMPONENT("pair.coul-soft-cross", kMixedLiquid, [] {
    backend::PairCoulSoft pair{2.5, 0.875, 0.5, 2, true};
    pair.set_lambda(0.375);
    return pair;
}());
} // namespace
