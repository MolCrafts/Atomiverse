#include "atomiverse/cpu/potentials/pair_coul_soft.h"
#include "atomiverse/cuda/potentials/pair_coul_soft.cuh"
#include "radial_helpers.h"

TEST(PairCoulSoft, LaunchMatchesCpu) {
    radial::compare(ATV::cpu::PairCoulSoft{3, 1},
                    ATV::cuda::PairCoulSoft{3, 1});
}

TEST(PairCoulSoft, LaunchChecksCoincidentSites) {
    radial::overlap(ATV::cuda::PairCoulSoft{3, 1}, true);
}
