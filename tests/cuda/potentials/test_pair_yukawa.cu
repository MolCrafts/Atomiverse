#include "atomiverse/cpu/potentials/pair_yukawa.h"
#include "atomiverse/cuda/potentials/pair_yukawa.cuh"
#include "radial_helpers.h"

TEST(PairYukawa, LaunchMatchesCpu) {
    radial::compare(ATV::cpu::PairYukawa{2, .8, 3},
                    ATV::cuda::PairYukawa{2, .8, 3});
}
