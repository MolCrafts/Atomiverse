/// @file tests/cuda/semiempirical/internal/test_nddo_hcore.cu
/// @brief CUDA NDDO core Hamiltonian `hcore`
///        (cuda/semiempirical/internal/nddo_hcore.cuh); never an SCF solve.
#include "cuda/semiempirical/internal/nddo_two_center_helpers.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
namespace gpu = ATV::cuda::semiempirical::internal;
namespace cpu = ATV::cpu::semiempirical;

class NddoHcore : public atv_test::semiempirical::NddoTwoCenterFixture
{
};

TEST_P(NddoHcore, HcoreAndFockReferencesHaveCompleteMolecularRows)
{
    // Both CPU references consume the same packed rows, including after a displacement.
    const auto check = [&] {
        ASSERT_EQ(system.neighbors.pairs().size(), static_cast<std::size_t>(np));
        for (int i = 1; i < na; ++i)
        {
            const auto row = system.neighbors.lower(i);
            ASSERT_EQ(row.size(), static_cast<std::size_t>(i));
            for (int j = 0; j < i; ++j)
                EXPECT_EQ(row[j], j);
        }
    };
    check();
    x[1] += 0.1;
    upload_geometry();
    check();
}

TEST_P(NddoHcore, HcoreMatchesCpuAcrossAllCHNOPairs)
{
    const auto x0 = x;
    const auto y0 = y;
    const auto z0 = z;
    for (double scale : {0.5, 1.0, 2.0, 8.0})
    {
        for (int i = 0; i < na; ++i)
        {
            x[i] = x0[i] * scale + 0.37;
            y[i] = y0[i] * scale - 0.21;
            z[i] = z0[i] * scale + 0.18;
        }
        upload_geometry();
        const auto expected = cpu::NDDOHCoreBuilder{}.build(system, hx.data(), hy.data(), hz.data());
        gpu::hcore(rows, n, atoms, dx, dy, dz, df, energy, status, stream);
        std::vector<double> actual(nn);
        double actual_core = 0;
        int error = -1;
        ASSERT_EQ(cudaMemcpyAsync(actual.data(), df, nn * sizeof(double), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&actual_core, energy, sizeof(double), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&error, status, sizeof(int), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(error, 0);
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i < n; ++i)
            {
                EXPECT_NEAR(actual[j * n + i], expected.packed_hcore[cpu::packed_index(i, j)], 3e-10)
                    << "i=" << i << " j=" << j << " scale=" << scale;
            }
        }
        EXPECT_NEAR(actual_core, expected.nuclear_repulsion_ev, 1e-10);
    }
}

TEST_P(NddoHcore, HcoreRejectsInvalidAndUnsupportedInputsThenRetries)
{
    const double saved_x = x[1];
    for (const double invalid_x : {x[0], std::numeric_limits<double>::quiet_NaN()})
    {
        x[1] = invalid_x;
        upload_geometry();
        gpu::hcore(rows, n, atoms, dx, dy, dz, df, energy, status, stream);
        int error = 0;
        ASSERT_EQ(cudaMemcpyAsync(&error, status, sizeof(int), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(error, 1);
    }
    x[1] = saved_x;
    upload_geometry();
    descriptors[0].atomic_number = 9;
    ASSERT_EQ(cudaMemcpyAsync(atoms, descriptors.data(), sizeof(gpu::NDDOAtom), cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    // Even the no-pair case must reject an unsupported identity.
    gpu::NddoRows single;
    single.reserve(1);
    gpu::hcore(single, 1, atoms, dx, dy, dz, df, energy, status, stream);
    int error = 0;
    ASSERT_EQ(cudaMemcpyAsync(&error, status, sizeof(int), cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(error, 2);
    descriptors[0].atomic_number = 1;
    ASSERT_EQ(cudaMemcpyAsync(atoms, descriptors.data(), sizeof(gpu::NDDOAtom), cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    gpu::hcore(rows, n, atoms, dx, dy, dz, df, energy, status, stream);
    double actual_core = 0;
    std::vector<double> actual(nn);
    ASSERT_EQ(cudaMemcpyAsync(&error, status, sizeof(int), cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(&actual_core, energy, sizeof(double), cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(actual.data(), df, nn * sizeof(double), cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(error, 0);
    const auto expected = cpu::NDDOHCoreBuilder{}.build(system, hx.data(), hy.data(), hz.data());
    EXPECT_NEAR(actual_core, expected.nuclear_repulsion_ev, 1e-10);
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(actual[j * n + i], expected.packed_hcore[cpu::packed_index(i, j)], 3e-10);
    }
}

INSTANTIATE_TEST_SUITE_P(AM1AndRM1, NddoHcore, ::testing::Bool());
} // namespace
