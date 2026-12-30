/// @file tests/cuda/minimize/test_cg.cu
/// @brief Unit tests of `cuda::minimizer::CG` (cuda/minimize/cg.cuh): its
///        default line search against the CPU one, the end of a search that
///        finds no lower energy, the recurrence with a fixed step, and the
///        image bookkeeping.
#include <gtest/gtest.h>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/cuda/minimize/cg.cuh"
#include "cuda/minimize/image_flag_helpers.h"
#include "cuda/minimize/line_search_helpers.h"

using namespace ATV;

TEST(CG, LaunchFollowsCpuSearchFromCompressedCrystal)
{
    using Mode = cuda::minimizer::LineSearchMode;
    atv_test::minimize::expect_follows_cpu<cpu::minimizer::CG, cuda::minimizer::CG>(
        cpu::minimizer::LineSearchMode::StrongWolfe, Mode::StrongWolfe);
    atv_test::minimize::expect_follows_cpu<cpu::minimizer::CG, cuda::minimizer::CG>(
        cpu::minimizer::LineSearchMode::Armijo, Mode::Armijo);
}

TEST(CG, LaunchStopsAtOriginWhenLineSearchFails)
{
    atv_test::minimize::expect_stops_at_origin<cuda::minimizer::CG>("cg_line_search_failed");
}

TEST(CG, LaunchWrapsAtomAndCountsImageCrossing)
{
    // First CG step is steepest descent: Δx = α0 F = 0.2 Å.
    cuda::minimizer::CG optimizer(0.2);
    optimizer.set_line_search(cuda::minimizer::LineSearchMode::Fixed);
    atv_test::minimize::expect_step_counts_crossing(std::move(optimizer), 0.2);
}

TEST(CG, LaunchMatchesCpuFletcherReevesAcrossBlocksAndRestart)
{
    // Two active rows in separate blocks. Their norm ratios differ, but the
    // global ratio is (1 + 1/4) / (1 + 4) = 1/4. The last force reverses
    // and doubles, making the candidate direction uphill.
    constexpr int n = 257;
    cpu::Frame host(n);
    host.box = cpu::Box::cubic(10);
    for (int i = 0; i < n; ++i)
    {
        host.span(kAtom_tag)[i] = i + 1;
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_x)[i] = host.span(kAtom_y)[i] = host.span(kAtom_z)[i] = 5;
    }
    atv_test::minimize::EdgeDevice dev(host);
    constexpr auto formula = minimizer::CGFormula::FletcherReeves;
    cpu::Context context;
    // The force scale has denominator 2048. Make even the half-unit force
    // an integral number of ticks in mixed mode and preserve displacements.
    constexpr double scale = 4096;
    constexpr double alpha = 0.25 / scale;
    cpu::minimizer::CG reference(alpha, formula);
    reference.set_line_search(cpu::minimizer::LineSearchMode::Fixed);
    reference.build({context, host});
    ATV::cuda::minimizer::CG cg(alpha, formula);
    cg.set_line_search(cuda::minimizer::LineSearchMode::Fixed);
    cg.build({dev.context, dev.frame});
    // Clear history with zero force, then test zero slope with gradients
    // (3,3) and (-11,5) distributed across the same two active rows.
    constexpr double forces[][2] = {{1, 2}, {1, 0.5}, {-2, -1}, {0, 0}, {-3, -3}, {11, -5}};
    for (const auto& force : forces)
    {
        const double x = force[0] * scale;
        const double z = force[1] * scale;
        host.span(kAtom_fx)[0] = x;
        host.span(kAtom_fz)[n - 1] = z;
        ATV::cuda::fixed_t fx{};
        ATV::cuda::fixed_t fz{};
        ASSERT_TRUE(ATV::cuda::encode_force(x, fx));
        ASSERT_TRUE(ATV::cuda::encode_force(z, fz));
        ATV_CUDA_CHECK(cudaMemcpy(dev.frame.atoms.fx, &fx, sizeof(fx), cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(cudaMemcpy(dev.frame.atoms.fz + n - 1, &fz, sizeof(fz), cudaMemcpyHostToDevice));
        cg.launch(dev.at(minimizer::Phase::search_direction));
        for (auto phase : {minimizer::Phase::search_direction, minimizer::Phase::line_search})
            reference.launch({context, host, slot_of(phase), 0});
    }
    cpu::Frame actual(n);
    dev.retrieve(actual);
    cg.destroy({dev.context, dev.frame});
    for (int i = 0; i < n; ++i)
    {
        EXPECT_EQ(actual.span(kAtom_x)[i], host.span(kAtom_x)[i]);
        EXPECT_EQ(actual.span(kAtom_y)[i], host.span(kAtom_y)[i]);
        EXPECT_EQ(actual.span(kAtom_z)[i], host.span(kAtom_z)[i]);
    }
}
