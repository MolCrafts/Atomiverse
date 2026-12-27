/// @file tests/cuda/semiempirical/internal/test_gfn1_geometry.cu
/// @brief Closed-form s and Cartesian p Gaussian checks in atomic units.
#include "atomiverse/cuda/semiempirical/internal/gfn1_geometry.cuh"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

namespace {
using G = ATV::cuda::semiempirical::internal::Gfn1Geometry;
class Gfn1Geometry : public ::testing::Test {
  protected:
    struct Data {
        G::Atom atoms[2] = {{1, 0.5, 1, 0}, {1, 0.5, 1, 0}};
        bool coupled[7];
        int offsets[3] = {0, 3, 5}, centers[5] = {0, 0, 0, 1, 1};
        G::Shell shells[5] = {{0, 1, 0, 1, -1, 0.5, 0, 1},
                              {1, 3, 0, 1, 0, 0, 0, 1},
                              {4, 1, 0, 1, -1, 0, 0, 1},
                              {5, 1, 0, 1, 0, 0, 0, 1}};
        G::Primitive prim{1, 1};
        G::Vector xyz[2] = {{{1, 0, 0}}, {{0, 0, 0}}};
        double hs[25], onsite[5], gamma[25], scale[25], s[49], h[49], rep[2];
        G::Vector ds[49], grad[2];
        double p[49], w[49], v[5], q[5], scratch[2];
    } host{}, *d = nullptr;
    G g{};
    const double overlap =
        std::pow(std::numbers::pi / 2., 1.5) * std::exp(-0.5);
    void SetUp() override {
        for (auto& x : host.hs)
            x = 1;
        host.w[4] = host.w[24] = -0.75;
        ASSERT_EQ(cudaMalloc(&d, sizeof(Data)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d, &host, sizeof(Data), cudaMemcpyHostToDevice),
                  cudaSuccess);
        g = {d->atoms, d->shells, &d->prim, d->hs, d->xyz, d->onsite,
             d->gamma, d->scale,  d->s,     d->h,  d->ds,  d->rep};
    }
    void TearDown() override { cudaFree(d); }
};

TEST_F(Gfn1Geometry, UpdateContractsCartesianShellsAndRefreshesOnsite) {
    g.update(2, 6, nullptr);
    ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_NEAR(host.onsite[0], -1.25, 1e-14);
    EXPECT_NEAR(host.gamma[2], 1 / std::sqrt(2.), 1e-14);
    EXPECT_NEAR(host.h[4], -1.125 * overlap, 1e-14);
    EXPECT_NEAR(host.s[10], -0.5 * overlap, 1e-14);
    EXPECT_NEAR(host.ds[16].x[1], -0.5 * overlap, 1e-14);
    EXPECT_NEAR(host.ds[26].x[1], 0.5 * overlap, 1e-14);
    host.xyz[0].x[0] = 2;
    ASSERT_EQ(
        cudaMemcpy(d->xyz, host.xyz, sizeof(host.xyz), cudaMemcpyHostToDevice),
        cudaSuccess);
    g.ds = nullptr;
    g.update(2, 6, nullptr);
    ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_NEAR(host.onsite[0], -1. - 0.5 / (1. + std::exp(8.)), 1e-14);
    EXPECT_NEAR(host.s[4], overlap * std::exp(-1.5), 1e-14);
}

TEST_F(Gfn1Geometry, GradientIncludesSignedFractionalPulayWeight) {
    g.update(2, 6, nullptr);
    g.gradient(2, 6, d->p, d->w, d->v, d->q, d->scratch, d->grad, nullptr);
    ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_NEAR(host.grad[0].x[0], -1.5 * overlap, 1e-14);
    EXPECT_NEAR(host.grad[1].x[0], 1.5 * overlap, 1e-14);
    for (auto& a : host.grad) {
        EXPECT_DOUBLE_EQ(a.x[1], 0);
        EXPECT_DOUBLE_EQ(a.x[2], 0);
    }
}
TEST_F(Gfn1Geometry, GradientUsesIpeaExtraShellAndLinearScreening) {
    host.shells[4] = {6, 1, 0, 1, 0, 0, 0, 1};
    host.q[2] = .5;
    host.q[4] = -.25;
    host.w[4] = host.w[24] = 0;
    ASSERT_EQ(cudaMemcpy(d, &host, sizeof(Data), cudaMemcpyHostToDevice),
              cudaSuccess);
    g.coupled = d->coupled;
    g.ipea = {5, d->offsets, d->centers};
    g.update(2, 7, nullptr);
    g.gradient(2, 7, d->p, d->w, d->v, d->q, d->scratch, d->grad, nullptr);
    ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_FALSE(host.coupled[2]);
    EXPECT_TRUE(host.coupled[1]);
    EXPECT_DOUBLE_EQ(host.gamma[2 * 5 + 4], .5);
    EXPECT_DOUBLE_EQ(host.gamma[2], 1.);
    EXPECT_DOUBLE_EQ(host.grad[0].x[0], .03125);
    EXPECT_DOUBLE_EQ(host.grad[1].x[0], -.03125);
}
} // namespace
