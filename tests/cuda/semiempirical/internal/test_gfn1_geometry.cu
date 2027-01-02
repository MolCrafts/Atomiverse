/// @file tests/cuda/semiempirical/internal/test_gfn1_geometry.cu
/// @brief Closed-form s and Cartesian p Gaussian checks in atomic units.
#include "atomiverse/cuda/semiempirical/internal/gfn1_geometry.cuh"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using G = ATV::cuda::semiempirical::internal::Gfn1Geometry;
class Gfn1Geometry : public ::testing::Test
{
  public:
    struct Data
    {
        int first[3] = {0, 2, 4}, atom[4] = {0, 0, 1, 1};
        G::Atom atoms[2] = {{1, 0.5, 1, 0}, {1, 0.5, 1, 0}};
        G::Shell shells[4] = {
            {0, 1, 0, 1, -1, 0.5, 0, 1}, {1, 3, 0, 1, 0, 0, 0, 1}, {4, 1, 0, 1, -1, 0, 0, 1}, {5, 1, 0, 1, 0, 0, 0, 1}};
        G::Primitive prim{1, 1};
        G::Vector xyz[2] = {{{1, 0, 0}}, {{0, 0, 0}}};
        double hs[16], onsite[4], gamma[16], scale[16], s[36], h[36], rep[2];
        G::Vector ds[36], grad[2];
        double p[36], w[36], v[4], q[4], scratch[2];
    } host{}, *d = nullptr;
    G g{};
    const double overlap = std::pow(std::numbers::pi / 2., 1.5) * std::exp(-0.5);
    void SetUp() override
    {
        for (auto& x : host.hs)
            x = 1;
        host.w[4] = host.w[24] = -0.75;
        ASSERT_EQ(cudaMalloc(&d, sizeof(Data)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d, &host, sizeof(Data), cudaMemcpyHostToDevice), cudaSuccess);
        g = {{4, d->first, d->atom},
             d->atoms,
             d->shells,
             &d->prim,
             d->hs,
             d->xyz,
             d->onsite,
             d->gamma,
             d->scale,
             d->s,
             d->h,
             d->ds,
             d->rep};
    }
    void TearDown() override { cudaFree(d); }
};

TEST_F(Gfn1Geometry, UpdateContractsCartesianShellsAndRefreshesOnsite)
{
    g.update(2, 6, nullptr);
    ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_NEAR(host.onsite[0], -1.25, 1e-14);
    EXPECT_NEAR(host.gamma[2], 1 / std::sqrt(2.), 1e-14);
    EXPECT_NEAR(host.h[4], -1.125 * overlap, 1e-14);
    EXPECT_NEAR(host.s[10], -0.5 * overlap, 1e-14);
    EXPECT_NEAR(host.ds[16].x[1], -0.5 * overlap, 1e-14);
    EXPECT_NEAR(host.ds[26].x[1], 0.5 * overlap, 1e-14);
    host.xyz[0].x[0] = 2;
    ASSERT_EQ(cudaMemcpy(d->xyz, host.xyz, sizeof(host.xyz), cudaMemcpyHostToDevice), cudaSuccess);
    g.ds = nullptr;
    g.update(2, 6, nullptr);
    ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_NEAR(host.onsite[0], -1. - 0.5 / (1. + std::exp(8.)), 1e-14);
    EXPECT_NEAR(host.s[4], overlap * std::exp(-1.5), 1e-14);
}

TEST_F(Gfn1Geometry, GradientDifferentiatesCenteredDipole)
{
    // At equal unit exponents the product is centered at the midpoint.
    // <py|y|s> is the Gaussian variance (1/4) times the s-s overlap.
    // At separation 1 Bohr along x its x derivative is minus this moment.
    g.field = {{0., 0.002, 0.}};
    host.p[16] = host.p[26] = 0.5;
    host.w[4] = host.w[24] = 0.;
    ASSERT_EQ(cudaMemcpy(d, &host, sizeof(Data), cudaMemcpyHostToDevice), cudaSuccess);
    g.update(2, 6, nullptr);
    g.gradient(2, 6, d->p, d->w, d->v, d->q, d->scratch, d->grad, nullptr);
    ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost), cudaSuccess);
    const double shift = 0.002 * 0.25 * overlap;
    EXPECT_NEAR(host.h[16], shift, 1e-14);
    EXPECT_NEAR(host.h[26], shift, 1e-14);
    EXPECT_NEAR(host.grad[0].x[0], -shift, 1e-14);
    EXPECT_NEAR(host.grad[1].x[0], shift, 1e-14);
}

TEST_F(Gfn1Geometry, UpdateScreensGaussianAndShortRangeTermsOnly)
{
    for (double r : {8., 25., 25.01})
    {
        host.xyz[0].x[0] = r;
        ASSERT_EQ(cudaMemcpy(d->xyz, host.xyz, sizeof(host.xyz), cudaMemcpyHostToDevice), cudaSuccess);
        g.update(2, 6, nullptr);
        ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost), cudaSuccess);
        // Equal unit exponents give a Gaussian exponent of r²/2 > 25.
        EXPECT_EQ(host.s[4], 0.);
        EXPECT_EQ(host.ds[4].x[0], 0.);
        EXPECT_EQ(host.onsite[0] < -1., r <= 25.);
        EXPECT_NEAR(host.gamma[2], 1 / std::sqrt(r * r + 1), 1e-14);
    }
}

TEST_F(Gfn1Geometry, GradientIncludesSignedFractionalPulayWeight)
{
    g.update(2, 6, nullptr);
    g.gradient(2, 6, d->p, d->w, d->v, d->q, d->scratch, d->grad, nullptr);
    ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_NEAR(host.grad[0].x[0], -1.5 * overlap, 1e-14);
    EXPECT_NEAR(host.grad[1].x[0], 1.5 * overlap, 1e-14);
    for (auto& a : host.grad)
    {
        EXPECT_DOUBLE_EQ(a.x[1], 0);
        EXPECT_DOUBLE_EQ(a.x[2], 0);
    }
}
} // namespace
