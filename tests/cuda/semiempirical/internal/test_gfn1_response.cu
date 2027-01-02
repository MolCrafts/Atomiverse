#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_response.cuh"
#include <cmath>
#include <gtest/gtest.h>

namespace
{
namespace internal = ATV::cuda::semiempirical::internal;

TEST(Gfn1Response, AdvanceRefreshesAfterStallingAndBeforeAcceptance)
{
    internal::ResponseStep step;
    EXPECT_FALSE(step.predicting());
    step.advance(0.1, 1e-9, 20);
    ASSERT_TRUE(step.predicting());
    step.advance(0.04, 1e-9, 19);
    step.advance(0.04, 1e-9, 18);
    step.advance(0.04, 1e-9, 17);
    EXPECT_FALSE(step.predicting());
    step.advance(0.03, 1e-9, 16);
    ASSERT_TRUE(step.predicting());
    step.advance(1e-12, 1e-9, 15);
    EXPECT_FALSE(step.predicting());
    step.advance(0.01, 1e-9, 1);
    EXPECT_FALSE(step.predicting());
}

TEST(Gfn1Response, AdvanceAllowsPulayToCorrectTheFirstLinearStep)
{
    internal::ResponseStep step;
    step.advance(0.01, 1e-9, 20, 2);
    step.advance(0.05, 1e-9, 19, 2);
    ASSERT_TRUE(step.predicting());
    step.advance(0.002, 1e-9, 18, 2);
    ASSERT_TRUE(step.predicting());
    step.advance(0.01, 1e-9, 17, 2);
    EXPECT_FALSE(step.predicting());
}

TEST(Gfn1Response, AdvanceReservesBothEnergiesForIpea)
{
    internal::ResponseStep step;
    step.advance(0.1, 1e-9, 3, 2);
    ASSERT_TRUE(step.predicting());
    step.advance(0.03, 1e-9, 2, 2);
    EXPECT_FALSE(step.predicting());
    step.advance(0.01, 1e-9, 1, 2);
    EXPECT_FALSE(step.predicting());

    // A trial reaching tolerance must be followed by two full solves
    // even when the iteration budget is large.
    step.advance(0.1, 1e-9, 20, 2);
    ASSERT_TRUE(step.predicting());
    step.advance(1e-12, 1e-9, 19, 2);
    EXPECT_FALSE(step.predicting());
    step.advance(1e-12, 1e-9, 18, 2);
    EXPECT_FALSE(step.predicting());
}

TEST(Gfn1Response, FermiResponseConservesCountAndHandlesDegeneracy)
{
    // Two electrons at kBT = 0.01 Eh. Symmetric levels have equal slopes,
    // so delta mu is the mean diagonal shift, 0.003 Eh. The symmetric part
    // of the off-diagonal perturbation is 0.001 Eh. Allow FP64 roundoff.
    constexpr double width = 0.01;
    struct Data
    {
        double eps[2], occ[2];
        double projected[4] = {0.002, 0.002, 0., 0.004};
        double moments[2], density[4];
    } host{}, *device = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&device, sizeof(Data)));
    for (bool degenerate : {false, true})
    {
        const double level = degenerate ? 0. : width * std::log(3.);
        host.eps[0] = -level;
        host.eps[1] = level;
        host.occ[0] = degenerate ? 1. : 1.5;
        host.occ[1] = 2. - host.occ[0];
        ATV_CUDA_CHECK(cudaMemcpy(device, &host, sizeof(Data), cudaMemcpyHostToDevice));
        internal::fermi_response(2, width, device->eps, device->occ, device->projected, device->moments,
                                 device->density, nullptr);
        ATV_CUDA_CHECK(cudaMemcpy(&host, device, sizeof(Data), cudaMemcpyDeviceToHost));
        EXPECT_NEAR(host.density[0] + host.density[3], 2., 1e-14);
        EXPECT_NEAR(host.density[0], degenerate ? 1.05 : 1.5375, 1e-14);
        EXPECT_NEAR(host.density[1], degenerate ? -0.05 : -0.001 / (2. * level), 1e-14);
        EXPECT_EQ(host.density[1], host.density[2]);
    }
    ATV_CUDA_CHECK(cudaFree(device));
}
} // namespace
