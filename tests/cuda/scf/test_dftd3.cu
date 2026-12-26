#include "atomiverse/cpu/scf/dftd3.h"
#include "atomiverse/cuda/scf/dftd3.cuh"
#include "d3_helpers.h"
#include <gtest/gtest.h>

namespace {
using namespace ATV;

TEST(D3BJ, LaunchMatchesCpuAcrossDirectedTiles) {
    atv_test::check_d3_tiles<cpu::scf::D3BJ, cuda::scf::D3BJ>(1, 0.3908, 0.566,
                                                              3.128, 12, 8);
}

TEST(D3BJ, LaunchAddsEnergyOnlyWhenRequested) {
    atv_test::check_d3_energy_requests<cuda::scf::D3BJ>();
}

TEST(D3BJ, ConstructorRejectsVanishingRadius) {
    EXPECT_THROW((cuda::scf::D3BJ{1, 1, 0, 0}), std::invalid_argument);
}
} // namespace
