/// @file tests/cuda/potentials/test_improper_harmonic.cu
/// @brief Single-launch checks of the signed harmonic improper law.
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/improper_harmonic.h"
#include "atomiverse/cuda/potentials/improper_harmonic.cuh"
#include "cuda/potentials/energy_term_helpers.h"

using namespace ATV;
using namespace atv_test::potentials;

TEST(ImproperHarmonic, ConstructorRejectsInvalidCoefficients)
{
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(ATV::cuda::ImproperHarmonic({}, {}), std::invalid_argument);
    EXPECT_THROW(ATV::cuda::ImproperHarmonic({1}, {0, 1}), std::invalid_argument);
    EXPECT_THROW(ATV::cuda::ImproperHarmonic({inf}, {0}), std::invalid_argument);
    EXPECT_THROW(ATV::cuda::ImproperHarmonic({1}, {-inf}), std::invalid_argument);
}

TEST(ImproperHarmonic, BuildRejectsMissingType)
{
    ChainsDeviceInput input(chains_frame());
    ATV::cuda::ImproperHarmonic style({1}, {0});
    EXPECT_THROW(style.build({input.context, input.frame}), std::runtime_error);
}

TEST(ImproperHarmonic, LaunchMatchesSignedEnergyAndCpuForcesAndVirial)
{
    // Unit central bonds cross x = L. Rotating the last bond from +y
    // towards −z and +z gives χ = −π/2 and +π/2 respectively.
    const double L = kBondedBox;
    const double r[][3] = {{L - 1, 2, 2}, {L - 1, 1, 2}, {0, 1, 2},     {0, 1, 1},     {L - 1, 5, 2}, {L - 1, 4, 2},
                           {0, 4, 2},     {0, 4, 3},     {L - 1, 8, 2}, {L - 1, 7, 2}, {0, 7, 2},     {0, 8, 2}};
    cpu::Frame host(12);
    for (int i = 0; i < 12; ++i)
    {
        host.span(kAtom_tag)[i] = i;
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_x)[i] = r[i][0];
        host.span(kAtom_y)[i] = r[i][1];
        host.span(kAtom_z)[i] = r[i][2];
    }
    host.box = cpu::Box::cubic(L);
    host.clear_tag_index();
    host.rebuild_tag_index(0, 12);
    host.add_improper(0, 1, 2, 3, 0);
    host.add_improper(4, 5, 6, 7, 1);
    // Planar quartet with a nonzero target. Reversal preserves the torque,
    // endpoint exchange reverses it. A disabled row contributes nothing.
    host.add_improper(11, 10, 9, 8, 1);
    host.add_improper(11, 9, 10, 8, 2);
    host.add_improper(8, 9, 10, 11, 3);
    ChainsDeviceInput input(host);

    const std::vector<double> K{0.75, 0.25, 0.5, 0};
    const std::vector<double> chi0{2.0, -0.3, 0.5, 1};
    cpu::Context ctx;
    cpu::ImproperHarmonic ref(K, chi0);
    ref.build({ctx, host});
    ref.launch({ctx, host, 0, 0, true, true});
    ref.destroy({ctx, host});

    ATV::cuda::ImproperHarmonic style(K, chi0);
    style.build({input.context, input.frame});
    style.launch({input.context, input.frame, 0, 0});
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    cpu::Frame result(12);
    ATV::cuda::to_cpu(input.frame, result);
    style.destroy({input.context, input.frame});

    // The first displacement exceeds π in magnitude and must stay unwrapped.
    const double d0 = -units::pi / 2 - chi0[0];
    const double d1 = units::pi / 2 - chi0[1];
    const double energy = K[0] * d0 * d0 + K[1] * d1 * d1 + K[1] * chi0[1] * chi0[1] + K[2] * chi0[2] * chi0[2];
    constexpr double tol = atv_test::tolerance<ATV::cuda::force_t>(1e-11, 16 * 12);
    EXPECT_NEAR(result.meta.get(kEnergyImproper), energy, tol);
    EXPECT_NEAR(result.span(kAtom_fy)[3], -2 * K[0] * d0, tol);
    EXPECT_NEAR(result.span(kAtom_fz)[8], 0.65, tol);
    expect_only_term(result, host, kEnergyImproper, tol);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < 12; ++i)
            EXPECT_NEAR(result.span(key)[i], host.span(key)[i], tol) << "row " << i;
    }
    for (int c = 0; c < 6; ++c)
        EXPECT_NEAR(result.meta.get(kStress)[c], host.meta.get(kStress)[c], tol) << "component " << c;
}

TEST(ImproperHarmonic, LaunchEnergyOnlyLeavesForcesAndStressUntouched)
{
    auto host = chains_frame();
    ChainsDeviceInput input(host);
    ATV::cuda::ImproperHarmonic style({0.1, 0.2}, {0.2, -0.3});
    style.build({input.context, input.frame});
    ATV::cuda::LaunchContext ctx{input.context, input.frame, 0, 0};
    ctx.forces_requested = false;
    ctx.stress_requested = false;
    style.launch(ctx);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    ATV::cuda::to_cpu(input.frame, host);
    style.destroy({input.context, input.frame});
    EXPECT_GT(host.meta.get(kEnergyImproper), 0);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < host.nlocal(); ++i)
            EXPECT_EQ(host.span(key)[i], 0);
    }
    for (int c = 0; c < 6; ++c)
        EXPECT_EQ(host.meta.get(kStress)[c], 0);
}

TEST(ImproperHarmonic, LaunchForceOnlyAccumulatesOverlappingTuples)
{
    auto host = chains_frame();
    ChainsDeviceInput input(host);
    const std::vector<double> K{0.1, 0.2};
    const std::vector<double> chi0{0.2, -0.3};
    cpu::Context runtime;
    cpu::ImproperHarmonic ref(K, chi0);
    ref.build({runtime, host});
    ref.launch({runtime, host, 0, 0, true, true});
    ref.destroy({runtime, host});
    ASSERT_GT(host.meta.get(kEnergyImproper), 0);

    ATV::cuda::ImproperHarmonic style(K, chi0);
    style.build({input.context, input.frame});
    ATV::cuda::LaunchContext ctx{input.context, input.frame, 0, 0};
    ctx.energy_requested = false;
    ctx.stress_requested = false;
    style.launch(ctx);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    cpu::Frame result(host.nlocal());
    ATV::cuda::to_cpu(input.frame, result);
    style.destroy({input.context, input.frame});

    EXPECT_EQ(result.meta.get(kEnergy), 0);
    EXPECT_EQ(result.meta.get(kEnergyImproper), 0);
    for (int c = 0; c < 6; ++c)
        EXPECT_EQ(result.meta.get(kStress)[c], 0);
    // In mixed and single precision the wrapped chain uses FP32 coordinates.
    constexpr double tol = atv_test::tolerance<ATV::cuda::pos_t>(1e-11, 128);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < host.nlocal(); ++i)
            EXPECT_NEAR(result.span(key)[i], host.span(key)[i], tol) << "row " << i;
    }
}

TEST(ImproperHarmonic, LaunchStressOnlyReducesAcrossBlocks)
{
    auto host = chains_frame();
    // Six chain tuples plus a full block, leaving a partial block to reduce.
    for (int i = 0; i < 128; ++i)
        host.add_improper(0, 1, 2, 3, 2);
    ChainsDeviceInput input(host);
    const std::vector<double> K{0.1, 0.2, 0.1 / 128};
    const std::vector<double> chi0{0.2, -0.3, 0.4};
    cpu::Context runtime;
    cpu::ImproperHarmonic ref(K, chi0);
    ref.build({runtime, host});
    ref.launch({runtime, host, 0, 0, true, true});
    ref.destroy({runtime, host});

    ATV::cuda::ImproperHarmonic style(K, chi0);
    style.build({input.context, input.frame});
    ATV::cuda::LaunchContext ctx{input.context, input.frame, 0, 0};
    ctx.energy_requested = false;
    ctx.forces_requested = false;
    ctx.stress_requested = true;
    style.launch(ctx);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    cpu::Frame result(host.nlocal());
    ATV::cuda::to_cpu(input.frame, result);
    style.destroy({input.context, input.frame});

    EXPECT_EQ(result.meta.get(kEnergy), 0);
    EXPECT_EQ(result.meta.get(kEnergyImproper), 0);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < host.nlocal(); ++i)
            EXPECT_EQ(result.span(key)[i], 0);
    }
    // FP32 coordinate rounding affects the wrapped chain's bond vectors.
    constexpr double tol = atv_test::tolerance<ATV::cuda::pos_t>(1e-11, 128);
    for (int c = 0; c < 6; ++c)
    {
        const double expected = host.meta.get(kStress)[c];
        EXPECT_NEAR(result.meta.get(kStress)[c], expected, rel(expected, tol)) << "component " << c;
    }
}
