/// @file tests/cuda/potentials/test_pair_born.cu
/// @brief Unit tests of `cuda::PairBorn` (cuda/potentials/pair_born.cuh): the
///        Tosi–Fumi NaCl melt of tests/cpu/dynamics/nacl_fixture.h, one
///        sampling step on both drivers: energy, pair energy, forces and
///        virial match the CPU style, with and without the tail correction.
#include <gtest/gtest.h>

#include "atomiverse/cuda/potentials/pair_born.cuh"
#include "cuda/dynamics/nacl_parity.h"

TEST(PairBorn, LaunchMatchesCpuEnergyForceAndVirialOnNaClMelt) {
    nacl_parity::expect_energy_force_virial_match_cpu(
        {/*born=*/true, /*coulomb=*/false, /*tail=*/false, /*field=*/0.0});
}

TEST(PairBorn, SetTailCorrectionMatchesCpuEnergyForceAndVirialOnNaClMelt) {
    nacl_parity::expect_energy_force_virial_match_cpu(
        {/*born=*/true, /*coulomb=*/false, /*tail=*/true, /*field=*/0.0});
}
