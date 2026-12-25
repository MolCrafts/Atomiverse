/// @file tests/cuda/potentials/test_coul_long.cu
/// @brief Unit tests of `cuda::CoulLong` (cuda/potentials/coul_long.cuh): with
///        its reciprocal partner (Ewald, PME) the whole Coulomb energy,
///        real-space plus self/mesh/background, is reported in the pair term
///        exactly as the same-settings CPU run; with Ewald on the molten-NaCl
///        model, energy, forces and virial of one sampling step match the
///        CPU style.
#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/potentials/coul_long.h"
#include "atomiverse/cuda/longrange/ewald.cuh"
#include "atomiverse/cuda/potentials/coul_long.cuh"
#include "cuda/dynamics/nacl_parity.h"
#include "cuda/potentials/pair_energy_term_helpers.h"
#ifdef ATV_HAS_KSPACE
#include "atomiverse/cpu/longrange/pme.h"
#include "atomiverse/cuda/longrange/pme.cuh"
#endif

using namespace ATV;
using atv_test::potentials::kAlpha;
using atv_test::potentials::kCut;
using atv_test::potentials::kMeshParity;
using atv_test::potentials::lattice_frame;
using atv_test::potentials::run_cpu;
using atv_test::potentials::run_cuda;

// Real-space Coulomb + Ewald (self, reciprocal and background terms).
TEST(CoulLong, LaunchReportsEnergyInPairTermLikeCpuUnderEwald) {
    const cpu::Frame c = run_cpu(lattice_frame(), cpu::CoulLong(kAlpha, kCut),
                                 cpu::KSpaceEwald(kAlpha, 1e-10));
    const cpu::Frame g = run_cuda(lattice_frame(), cuda::CoulLong(kAlpha, kCut),
                                  cuda::KSpaceEwald(kAlpha, 1e-10));
    atv_test::potentials::expect_only_term(g, c, kEnergyPair, kMeshParity);
}

#ifdef ATV_HAS_KSPACE
TEST(CoulLong, LaunchReportsEnergyInPairTermLikeCpuUnderPme) {
    const cpu::Frame c = run_cpu(lattice_frame(), cpu::CoulLong(kAlpha, kCut),
                                 cpu::KSpacePME(kAlpha, 0.5, 6));
    const cpu::Frame g = run_cuda(lattice_frame(), cuda::CoulLong(kAlpha, kCut),
                                  cuda::KSpacePME(kAlpha, 0.5, 6));
    atv_test::potentials::expect_only_term(g, c, kEnergyPair, kMeshParity);
}
#endif

TEST(CoulLong, LaunchMatchesCpuEnergyForceAndVirialOnNaClMelt) {
    nacl_parity::expect_energy_force_virial_match_cpu(
        {/*born=*/false, /*coulomb=*/true, /*tail=*/false, /*field=*/0.0});
}

TEST(CoulLong, LaunchCorrectsBondedEnergyForceAndVirial) {
    nacl_parity::expect_energy_force_virial_match_cpu(
        {.born = false, .weighted = true});
}

TEST(CoulLong, AddCurvatureCorrectsBareHessian) {
    nacl_parity::expect_curvature_matches_cpu(
        {.born = false, .weighted = true});
}
