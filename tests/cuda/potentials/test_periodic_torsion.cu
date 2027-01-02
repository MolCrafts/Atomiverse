/// @file tests/cuda/potentials/test_periodic_torsion.cu
/// @brief Unit tests of the periodic-torsion styles of
///        cuda/potentials/periodic_torsion.cuh (`DihedralCharmm`,
///        `DihedralFourier`, `ImproperCvff`): each reports its energy in its
///        own term exactly as the same-settings CPU style; and the shared
///        `PeriodicTorsionSet::compute` gives one MD step of bonded chains
///        that matches the CPU styles in every units style.
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/dihedral_fourier.h"
#include "atomiverse/cpu/potentials/improper_cvff.h"
#include "atomiverse/cuda/frame/force_codec.h"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"
#include "cuda/dynamics/md_parity_helpers.h"
#include "cuda/potentials/energy_term_helpers.h"

using namespace ATV;

TEST(DihedralCharmm, LaunchReportsEnergyInDihedralTermLikeCpu)
{
    atv_test::potentials::expect_bonded_term(cpu::DihedralCharmm({0.03, 0.012}, {3, 2}, {0.0, 3.14159265358979}),
                                             cuda::DihedralCharmm({0.03, 0.012}, {3, 2}, {0.0, 3.14159265358979}),
                                             kEnergyDihedral);
}

TEST(DihedralFourier, LaunchReportsEnergyInDihedralTermLikeCpu)
{
    const std::vector<std::vector<TorsionTerm>> terms = {
        {{0.02, 1, 0.0}, {0.015, 2, 3.14159265358979}, {0.004, 3, 0.3}},
        {{0.01, 4, 1.1}, {0.006, 6, -0.4}, {0.003, 0, 0.0}}};
    atv_test::potentials::expect_bonded_term(cpu::DihedralFourier(terms), cuda::DihedralFourier(terms),
                                             kEnergyDihedral);
}

TEST(ImproperCvff, LaunchReportsEnergyInImproperTermLikeCpu)
{
    atv_test::potentials::expect_bonded_term(cpu::ImproperCvff({0.05, 0.02}, {-1, 1}, {2, 3}),
                                             cuda::ImproperCvff({0.05, 0.02}, {-1, 1}, {2, 3}), kEnergyImproper);
}

TEST(PeriodicTorsionSet, ComputeFourierDihedralsAndCvffImpropersMatchCpuAfterOneMdStep)
{
    atv_test::dynamics::expect_one_step_matches_cpu("DihedralFourierImproperCvff");
}

TEST(PeriodicTorsionSet, ComputeCharmmDihedralsMatchCpuAfterOneMdStep)
{
    atv_test::dynamics::expect_one_step_matches_cpu("DihedralCharmm");
}

TEST(DihedralCharmm, ProfileCategoryIsBond)
{
    EXPECT_EQ(cuda::DihedralCharmm({0.03}, {3}, {0.0}).profile_category(), ProfileCategory::bond);
}

TEST(ImproperCvff, LaunchNearPlanarVirialMatchesCpu)
{
    using namespace atv_test::potentials;
    auto frame = chains_frame();
    // Tilt the plane so endpoint forces have measurable components on all
    // axes. The small displacement out of that plane drives the virial.
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        // Give both backends identical coordinates even with FP32 storage.
        for (auto axis : {kAtom_x, kAtom_y})
        {
            auto& coordinate = frame.span(axis)[i];
            coordinate = std::round(coordinate * 1024) / 1024;
        }
        frame.span(kAtom_z)[i] = 5.0 + frame.span(kAtom_y)[i] / 8.0 + (i % 3) / 4096.0;
    }
    expect_torsion_parity(frame, cpu::ImproperCvff({0.5, 0.25}, {-1, -1}, {2, 2}),
                          cuda::ImproperCvff({0.5, 0.25}, {-1, -1}, {2, 2}), {&kEnergyImproper});
    ASSERT_GT(frame.meta.get(kEnergyImproper), 0);
}

TEST(DihedralCharmm, LaunchCombinesAngularAndWeightedForcesAndVirialLikeCpu)
{
    using namespace atv_test::potentials;
    // 132 torsions exercise a full reduction block and a four-lane tail.
    auto frame = chains_frame(22);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        for (auto axis : {kAtom_x, kAtom_y, kAtom_z})
        {
            auto& coordinate = frame.span(axis)[i];
            coordinate = std::round(coordinate * 1024) / 1024;
        }
        frame.span(kAtom_charge)[i] = i % 2 ? -0.5 : 0.75;
    }
    const std::vector<LJTypeCoeff> rows = {{0, 1, 0.5, 2}};
    expect_torsion_parity(frame, cpu::DihedralCharmm({0.5, 0.25}, {3, 2}, {0.3, 0}, {0.5, 1}, rows),
                          cuda::DihedralCharmm({0.5, 0.25}, {3, 2}, {0.3, 0}, {0.5, 1}, rows),
                          {&kEnergyDihedral, &kEnergyPair});
}

TEST(DihedralFourier, LaunchInATriclinicCellMatchesCpu)
{
    using namespace atv_test::potentials;
    auto frame = chains_frame(22);
    auto cell = Mat3::diagonal(kBondedBox, kBondedBox, kBondedBox);
    cell(0, 1) = 3.5;
    cell(0, 2) = -2.25;
    cell(1, 2) = 1.75;
    frame.box = cpu::Box(cell);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        for (auto axis : {kAtom_x, kAtom_y, kAtom_z})
        {
            auto& coordinate = frame.span(axis)[i];
            coordinate = std::round(coordinate * 1024) / 1024;
        }
        // Every fourth atom is given by its image along the tilted axis c.
        if (i % 4 == 0)
        {
            frame.span(kAtom_x)[i] += cell(0, 2);
            frame.span(kAtom_y)[i] += cell(1, 2);
            frame.span(kAtom_z)[i] += cell(2, 2);
        }
    }
    const std::vector<std::vector<TorsionTerm>> terms = {{{0.5, 1, 0.0}, {0.25, 2, 3.14159265358979}, {0.1, 3, 0.3}},
                                                         {{0.4, 4, 1.1}, {0.2, 6, -0.4}, {0.3, 5, 0.0}}};
    expect_torsion_parity(frame, cpu::DihedralFourier(terms), cuda::DihedralFourier(terms), {&kEnergyDihedral});
}

TEST(DihedralCharmm, LaunchReportsWeightedEndpointsInPairTermLikeCpu)
{
    const std::vector<LJTypeCoeff> rows = {{0, 0, 0.5, 1}, {1, 1, 0.25, 1.2}};
    atv_test::potentials::expect_bonded_term(cpu::DihedralCharmm({0, 0}, {1, 2}, {0, 0}, {0.5, 1}, rows),
                                             cuda::DihedralCharmm({0, 0}, {1, 2}, {0, 0}, {0.5, 1}, rows), kEnergyPair);
}

TEST(DihedralCharmm, LaunchForceOnlyUsesBondedImageForCollinearEndpoints)
{
    using namespace atv_test::potentials;
    auto frame = chains_frame();
    // Three bonds cross x=14 and span +8, while the nearest image is -6.
    constexpr double x[] = {13, 3, 5, 7, 9};
    for (int i = 0; i < 5; ++i)
    {
        frame.span(kAtom_x)[i] = x[i];
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
        frame.span(kAtom_charge)[i] = 1;
    }
    ChainsDeviceInput input(frame);
    cuda::DihedralCharmm style({0, 0}, {1, 1}, {0, 0}, {.5, 0}, {{0, 1, 0, 1}});
    style.build({input.context, input.frame});
    cuda::LaunchContext ctx{input.context, input.frame, 0, 0};
    ctx.energy_requested = ctx.stress_requested = false;
    style.launch(ctx);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    cuda::to_cpu(input.frame, frame);
    style.destroy({input.context, input.frame});
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -1. / 128, cuda::kForceFixedResolution);
    EXPECT_NEAR(frame.span(kAtom_fx)[3], 1. / 128, cuda::kForceFixedResolution);
    EXPECT_EQ(frame.meta.get(kEnergyPair), 0);
    EXPECT_EQ(frame.meta.get(kStress)[0], 0);
}
