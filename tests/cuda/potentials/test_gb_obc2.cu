#include "atomiverse/cpu/potentials/gb_obc2.h"
#include "atomiverse/cuda/potentials/gb_obc2.cuh"
#include "cuda/open_space_helpers.h"
#include "gb_obc_helpers.h"

TEST(GbObc2, LaunchMatchesCpu) {
    atv_test::check_obc<ATV::cpu::GbObc2, ATV::cuda::GbObc2>();
}

TEST(GbObc2, LaunchKeepsAMoleculeAcrossTheCellFaceWhole) {
    atv_test::check_obc_across_face<ATV::cuda::GbObc2>();
}
