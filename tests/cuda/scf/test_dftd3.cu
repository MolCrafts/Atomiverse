#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/scf/dftd3.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/scf/dftd3.cuh"
#include "d3_helpers.h"
#include <gtest/gtest.h>

namespace {
using namespace ATV;

TEST(D3BJ, LaunchMatchesCpuAcrossDirectedTiles) {
    cpu::Evaluate host;
    cuda::Evaluate device(true, false);
    host.set_units("metal");
    device.set_units("metal");
    host.set_evaluator(cpu::scf::D3BJ{1, 0.3908, 0.566, 3.128, 12, 8});
    device.set_neighbor(cuda::NeighborList{7, 0.5});
    device.set_evaluator(cuda::scf::D3BJ{1, 0.3908, 0.566, 3.128, 12, 8});
    atv_test::check_d3_tiles(host, device);
}

TEST(D3BJ, LaunchAddsEnergyOnlyWhenRequested) {
    atv_test::check_d3_energy_requests<cuda::scf::D3BJ>();
}

TEST(D3BJ, ConstructorRejectsVanishingRadius) {
    EXPECT_THROW((cuda::scf::D3BJ{1, 1, 0, 0}), std::invalid_argument);
}
} // namespace
