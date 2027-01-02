/// @file tests/cuda/semiempirical/internal/test_gfn1_scc.cu
/// @brief Fixed shell interactions, independent of the generalized eigensolve.
#include "atomiverse/cuda/semiempirical/internal/gfn1_scc.cuh"
#include <gtest/gtest.h>
#include <stdexcept>

namespace
{
using Scc = ATV::cuda::semiempirical::internal::Gfn1Scc;
class Gfn1Scc : public ::testing::Test
{
  public:
    struct Data
    {
        int first[2] = {0, 2}, atom[2] = {0, 0};
        int shell[4] = {0, 1, 1, 1};
        double q[2] = {0.5, -0.25};
        double gamma[4] = {1, 0.5, 0.5, 2};
        double gamma3 = -3;
        double s[16] = {1, 0.25, 0, 0, 0.25, 1};
        double h0[16] = {-1, 0.5, 0, 0, 0.5};
        double p[16] = {1, 0.25, 0, 0, 0.25};
        double entropy = 2;
        double v[2], h[16], charge, energy, free_energy;
    } host{}, *d = nullptr;
    void SetUp() override
    {
        host.s[10] = host.s[15] = 1;
        host.h0[15] = -0.5;
        host.p[15] = 0.75;
        ASSERT_EQ(cudaMalloc(&d, sizeof(Data)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d, &host, sizeof(Data), cudaMemcpyHostToDevice), cudaSuccess);
    }
    void TearDown() override { cudaFree(d); }
};

TEST_F(Gfn1Scc, ConstructorRejectsInconsistentShellCounts)
{
    EXPECT_THROW(Scc(2, 2, {2, d->first, d->atom}), std::invalid_argument);
    EXPECT_THROW(Scc(1, 3, {2, d->first, d->atom}), std::invalid_argument);
    EXPECT_THROW(Scc(1, 6, {2, d->first, d->atom}), std::invalid_argument);
}

TEST_F(Gfn1Scc, HamiltonianAppliesAtomicCubicShiftToBothShells)
{
    Scc(1, 4, {2, d->first, d->atom})
        .hamiltonian(d->q, d->gamma, &d->gamma3, d->shell, d->s, d->h0, d->v, d->h, nullptr);
    ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost), cudaSuccess);
    // gamma*q = (3/8,-1/4), common shift = -3/16.
    EXPECT_DOUBLE_EQ(host.v[0], 0.1875);
    EXPECT_DOUBLE_EQ(host.v[1], -0.4375);
    EXPECT_DOUBLE_EQ(host.h[0], -0.8125);
    EXPECT_DOUBLE_EQ(host.h[1], 0.46875);
    EXPECT_DOUBLE_EQ(host.h[4], 0.46875);
    EXPECT_DOUBLE_EQ(host.h[15], -0.9375);
}

TEST_F(Gfn1Scc, ElectronicEnergyCountsCubicOnceAndSubtractsEntropy)
{
    Scc(1, 4, {2, d->first, d->atom})
        .electronic_energy(d->q, d->gamma, &d->gamma3, d->p, d->h0, 0.03125, &d->entropy, &d->charge, &d->energy,
                           &d->free_energy, nullptr);
    ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost), cudaSuccess);
    // Tr(P H0) = -9/8, quadratic = 1/8, cubic = -1/64.
    EXPECT_DOUBLE_EQ(host.charge, -0.25);
    EXPECT_DOUBLE_EQ(host.energy, -1.015625);
    EXPECT_DOUBLE_EQ(host.free_energy, -1.078125);
}
} // namespace
