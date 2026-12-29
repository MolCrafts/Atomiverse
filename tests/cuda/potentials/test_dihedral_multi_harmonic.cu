/// @file tests/cuda/potentials/test_dihedral_multi_harmonic.cu
/// @brief Unit tests of `cuda::DihedralMultiHarmonic`
///        (cuda/potentials/dihedral_multi_harmonic.cuh): the dihedral energy
///        term against the same-settings CPU style, and one MD step of
///        bonded chains (with harmonic bonds and angles) against the CPU
///        styles in every units style.
#include <array>
#include <gtest/gtest.h>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"
#include "atomiverse/cuda/potentials/dihedral_multi_harmonic.cuh"
#include "cuda/dynamics/md_parity_helpers.h"
#include "cuda/potentials/energy_term_helpers.h"

using namespace ATV;

TEST(DihedralMultiHarmonic, LaunchReportsEnergyInDihedralTermLikeCpu)
{
    const std::vector<std::vector<double>> cpu_coeffs = {{0.1, -0.2, 0.3, 0.05, -0.04}, {0.2, 0.1, -0.15, 0.02, 0.01}};
    const std::vector<std::array<double, 5>> cuda_coeffs = {{0.1, -0.2, 0.3, 0.05, -0.04},
                                                            {0.2, 0.1, -0.15, 0.02, 0.01}};
    atv_test::potentials::expect_bonded_term(cpu::DihedralMultiHarmonic(cpu_coeffs),
                                             cuda::DihedralMultiHarmonic(cuda_coeffs), kEnergyDihedral);
}

TEST(DihedralMultiHarmonic, LaunchWithHarmonicBondsAndAnglesMatchesCpuAfterOneMdStep)
{
    atv_test::dynamics::expect_one_step_matches_cpu("BondAngleDihedralHarmonic");
}
