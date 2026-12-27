#include "atomiverse/cpu/potentials/pair_morse.h"
#include "atomiverse/cuda/potentials/pair_morse.cuh"
#include "radial_helpers.h"

TEST(PairMorse, LaunchMatchesCpu) {
    radial::compare(ATV::cpu::PairMorse{1.5, 2, 1.1, 3},
                    ATV::cuda::PairMorse{1.5, 2, 1.1, 3});
}
