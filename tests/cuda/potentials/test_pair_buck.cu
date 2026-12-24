#include "atomiverse/cpu/potentials/pair_buck.h"
#include "atomiverse/cuda/potentials/pair_buck.cuh"
#include "radial_helpers.h"

TEST(PairBuck, LaunchMatchesCpu) {
    radial::compare(ATV::cpu::PairBuck{100, .25, 1, 3},
                    ATV::cuda::PairBuck{100, .25, 1, 3});
}
