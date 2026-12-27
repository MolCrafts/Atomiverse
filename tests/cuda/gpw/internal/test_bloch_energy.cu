#include "../../../../src/cuda/gpw/internal/bloch_energy.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include <gtest/gtest.h>
#include <vector>

namespace {
using ATV::cuda::gpw::internal::BlochTerm;

TEST(BlochEnergy, BlochEnergyCombinesComplexSpinPairsWithSignedWeights) {
    // More than 256 partials, including a final tile with one entry.
    constexpr int n = 129, nn = n * n, count = 4;
    const int blocks = count * ATV::cuda::grid_size(nn);
    std::vector<double2> host((count + 2) * nn);
    double2* matrices;
    double* scratch;
    BlochTerm* terms;
    ATV_CUDA_CHECK(
        ATV::cuda::device_malloc(&matrices, host.size() * sizeof(double2)));
    ATV_CUDA_CHECK(
        ATV::cuda::device_malloc(&scratch, (2 * blocks + 2) * sizeof(double)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&terms, count * sizeof(BlochTerm)));
    BlochTerm descriptors[count];
    // Off-diagonal conjugate pair contributes (16, -14) per unit amplitude.
    host[1] = {2., 3.};
    host[n] = {2., -3.};
    host[nn + 1] = {1., -4.};
    host[nn + n] = {1., 4.};
    host[nn - 1] = {1., 0.};
    host[2 * nn - 1] = {-2., 0.};
    const double amplitude[] = {1., 2., 3., 5.};
    for (int i = 0; i < count; ++i) {
        const int start = (i + 2) * nn;
        host[start + 1] = {amplitude[i], 2 * amplitude[i]};
        host[start + n] = {amplitude[i], -2 * amplitude[i]};
        host[start + nn - 1] = {1., 0.};
        descriptors[i] = {matrices + start, matrices, matrices + nn,
                          i < 2 ? 1.5 : -0.5};
    }
    ATV_CUDA_CHECK(cudaMemcpy(matrices, host.data(),
                              host.size() * sizeof(double2),
                              cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpy(terms, descriptors, sizeof(descriptors),
                              cudaMemcpyHostToDevice));
    ATV::cuda::gpw::internal::bloch_energy(terms, count, nn, scratch + 2,
                                           scratch, scratch + 1, nullptr);
    double result[2];
    ATV_CUDA_CHECK(
        cudaMemcpy(result, scratch, sizeof(result), cudaMemcpyDeviceToHost));
    // The signed sum leaves half an off-diagonal pair and two diagonals.
    EXPECT_DOUBLE_EQ(result[0], 10.);
    EXPECT_DOUBLE_EQ(result[1], -11.);
    ATV_CUDA_CHECK(cudaFree(terms));
    ATV_CUDA_CHECK(cudaFree(scratch));
    ATV_CUDA_CHECK(cudaFree(matrices));
}
} // namespace
