#include "atomiverse/cpu/potentials/pair_lj_soft.h"
#include "atomiverse/cuda/potentials/pair_lj_soft.cuh"
#include "radial_helpers.h"

TEST(PairLJSoft, LaunchMatchesCpu) {
    radial::compare(ATV::cpu::PairLJSoft{1, 1, 3},
                    ATV::cuda::PairLJSoft{1, 1, 3});
}

TEST(PairLJSoft, LaunchChecksCoincidentSites) {
    radial::overlap(ATV::cuda::PairLJSoft{1, 1, 3}, false);
}
