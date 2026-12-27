/// @file tests/cuda/semiempirical/internal/test_gfn1_scc.cu
/// @brief Fixed shell interactions, independent of the generalized eigensolve.
#include "atomiverse/cuda/semiempirical/internal/gfn1_scc.cuh"
#include <gtest/gtest.h>
#include <stdexcept>

namespace {
using Scc = ATV::cuda::semiempirical::internal::Gfn1Scc;
class Gfn1Scc : public ::testing::Test {
  protected:
    struct Data {
        int shell[4] = {0, 1, 1, 1};
        double q[2] = {0.5, -0.25};
        double gamma[4] = {1, 0.5, 0.5, 2};
        double gamma3 = -3;
        double s[16] = {1, 0.25, 0, 0, 0.25, 1};
        double h0[16] = {-1, 0.5, 0, 0, 0.5};
        double p[16] = {1, 0.25, 0, 0, 0.25};
        double entropy = 2;
        double* batch;
        int info, error;
        double v[2], h[16], charge, energy, free_energy;
    } host{}, *d = nullptr;
    void SetUp() override {
        host.s[10] = host.s[15] = 1;
        host.h0[15] = -0.5;
        host.p[15] = 0.75;
        ASSERT_EQ(cudaMalloc(&d, sizeof(Data)), cudaSuccess);
        host.batch = d->h;
        ASSERT_EQ(cudaMemcpy(d, &host, sizeof(Data), cudaMemcpyHostToDevice),
                  cudaSuccess);
    }
    void TearDown() override { cudaFree(d); }
};

TEST_F(Gfn1Scc, ConstructorRejectsInconsistentShellCounts) {
    EXPECT_THROW(Scc(2, 2), std::invalid_argument);
    EXPECT_THROW(Scc(1, 3), std::invalid_argument);
    EXPECT_THROW(Scc(1, 6), std::invalid_argument);
}

#ifndef ATV_GPU_HIP
TEST_F(Gfn1Scc, OrthogonalizeProducesMetricIdentityAndRetainsFailure) {
    cusolverDnHandle_t solver;
    cublasHandle_t blas;
    ASSERT_EQ(cusolverDnCreate(&solver), CUSOLVER_STATUS_SUCCESS);
    ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
    for (double coupling : {0.25, 1., 0.25}) {
        host.s[1] = host.s[4] = coupling;
        ASSERT_EQ(cudaMemcpy(d, &host, sizeof(Data), cudaMemcpyHostToDevice),
                  cudaSuccess);
        Scc(1, 4).orthogonalize(solver, blas, d->s, d->h, &d->batch, d->p,
                                &d->info, &d->error, nullptr);
        int previous = host.error;
        ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(host.error, coupling == 1. ? -2 : previous);
        if (coupling == 1.)
            continue;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                double dot = 0;
                for (int k = 0; k < 4; ++k)
                    for (int l = 0; l < 4; ++l)
                        dot += host.p[4 * i + k] * host.s[4 * l + k]
                               * host.p[4 * j + l];
                EXPECT_NEAR(dot, i == j ? 1. : 0., 1e-14);
            }
    }
    cublasDestroy(blas);
    cusolverDnDestroy(solver);
}
#endif

TEST_F(Gfn1Scc, HamiltonianAppliesAtomicCubicShiftToBothShells) {
    Scc(1, 4).hamiltonian(d->q, d->gamma, &d->gamma3, d->shell, d->s, d->h0,
                          d->v, d->h, nullptr);
    ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost),
              cudaSuccess);
    // gamma*q = (3/8,-1/4), common shift = -3/16.
    EXPECT_DOUBLE_EQ(host.v[0], 0.1875);
    EXPECT_DOUBLE_EQ(host.v[1], -0.4375);
    EXPECT_DOUBLE_EQ(host.h[0], -0.8125);
    EXPECT_DOUBLE_EQ(host.h[1], 0.46875);
    EXPECT_DOUBLE_EQ(host.h[4], 0.46875);
    EXPECT_DOUBLE_EQ(host.h[15], -0.9375);
}

TEST_F(Gfn1Scc, ElectronicEnergyCountsCubicOnceAndSubtractsEntropy) {
    Scc(1, 4).electronic_energy(d->q, d->gamma, &d->gamma3, d->p, d->h0,
                                0.03125, &d->entropy, &d->charge, &d->energy,
                                &d->free_energy, nullptr);
    ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost),
              cudaSuccess);
    // Tr(P H0) = -9/8, quadratic = 1/8, cubic = -1/64.
    EXPECT_DOUBLE_EQ(host.charge, -0.25);
    EXPECT_DOUBLE_EQ(host.energy, -1.015625);
    EXPECT_DOUBLE_EQ(host.free_energy, -1.078125);
}
} // namespace
