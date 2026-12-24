#include "atomiverse/cpu/potentials/pair_wca.h"
#include "atomiverse/cuda/potentials/pair_wca.cuh"
#include "radial_helpers.h"

TEST(PairWCA, LaunchMatchesCpu) {
    radial::compare(ATV::cpu::PairWCA{1, 1}, ATV::cuda::PairWCA{1, 1});
}
