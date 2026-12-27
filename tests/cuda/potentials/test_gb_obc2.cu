#include "atomiverse/cpu/potentials/gb_obc2.h"
#include "atomiverse/cuda/potentials/gb_obc2.cuh"
#include "gb_obc_helpers.h"

TEST(GbObc2, LaunchMatchesCpu) {
    atv_test::check_obc<ATV::cpu::GbObc2, ATV::cuda::GbObc2>();
}
