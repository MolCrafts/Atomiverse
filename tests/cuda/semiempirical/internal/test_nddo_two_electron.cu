/// @file tests/cuda/semiempirical/internal/test_nddo_two_electron.cu
/// @brief CUDA two-center NDDO primitives of
///        cuda/semiempirical/internal/nddo_two_electron.cuh
///        (two_center_integrals, two_center_fock); never an SCF solve.
#include "cuda/semiempirical/internal/nddo_two_center_helpers.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace gpu = ATV::cuda::semiempirical::internal;
namespace cpu = ATV::cpu::semiempirical;

class NddoTwoElectron : public atv_test::semiempirical::NddoTwoCenterFixture {};

TEST_P(NddoTwoElectron,
       TwoCenterIntegralsMatchCpuAcrossElementsAxesAndDistances) {
    const auto x0 = x, y0 = y, z0 = z;
    for (const double scale : {0.5, 1.0, 2.0, 8.0}) {
        for (int i = 0; i < na; ++i) {
            x[i] = x0[i] * scale + 0.37;
            y[i] = y0[i] * scale - 0.21;
            z[i] = z0[i] * scale + 0.18;
        }
        upload_geometry();
        gpu::two_center_integrals(na, atoms, dx, dy, dz, tiles, status, stream);
        std::vector<double> actual(np * 100);
        int error = -1;
        ASSERT_EQ(cudaMemcpyAsync(actual.data(), tiles,
                                  actual.size() * sizeof(double),
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&error, status, sizeof(error),
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(error, 0);
        for (int i = 1; i < na; ++i) {
            for (int j = 0; j < i; ++j) {
                cpu::NDDOTwoCenterIntegralBlock expected;
                cpu::build_two_center_integral_block(
                    system, hx.data(), hy.data(), hz.data(), i, j, expected);
                const int pair = i * (i - 1) / 2 + j;
                for (int p = 0; p < 10; ++p)
                    for (int q = 0; q < 10; ++q) {
                        const double want =
                            p < expected.n_pairs_i && q < expected.n_pairs_j
                                ? expected.at(p, q)
                                : 0.0;
                        EXPECT_NEAR(actual[pair * 100 + p * 10 + q], want,
                                    3e-12)
                            << "atoms=" << i << ',' << j << " local=" << p
                            << ',' << q << " scale=" << scale;
                    }
            }
        }
    }
}

TEST_P(NddoTwoElectron, TwoCenterIntegralsReportInvalidGeometryAndRetry) {
    const double saved_x = x[1];
    x[1] = x[0];
    upload_geometry(); // Pair (1,0) now coincides exactly.
    gpu::two_center_integrals(na, atoms, dx, dy, dz, tiles, status, stream);
    int error = 0;
    std::array<double, 100> invalid_tile{};
    ASSERT_EQ(cudaMemcpyAsync(&error, status, sizeof(int),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(invalid_tile.data(), tiles, sizeof(invalid_tile),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(error, 1);
    for (double value : invalid_tile)
        EXPECT_TRUE(std::isnan(value));

    x[1] = saved_x;
    upload_geometry();
    gpu::two_center_integrals(na, atoms, dx, dy, dz, tiles, status, stream);
    ASSERT_EQ(cudaMemcpyAsync(&error, status, sizeof(int),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(error, 0);
}

// The electronic energy E(P, H, F) is evaluated on the device two-center Fock
// as a further check of that Fock matrix; electronic_energy itself is tested
// in test_nddo_fock.cu.
TEST_P(NddoTwoElectron, TwoCenterFockMatchesCpuWithMixedSpinDensity) {
    const auto expected = cpu::NDDOFockBuilder{}.add_two_center(
        system, hx.data(), hy.data(), hz.data(), packed_h, packed_p,
        packed_spin);
    const double want_energy =
        cpu::electronic_energy_ev(n, packed_p, packed_h, expected);
    for (int repeat = 0; repeat < 2; ++repeat) {
        ASSERT_EQ(cudaMemcpyAsync(df, dh, nn * sizeof(double),
                                  cudaMemcpyDeviceToDevice, stream),
                  cudaSuccess);
        gpu::two_center_fock(na, n, atoms, dx, dy, dz, dp, ds, df, status,
                             stream);
        gpu::electronic_energy(n, dp, dh, df, energy, scratch, scratch_bytes,
                               stream);
        std::vector<double> actual(nn);
        double actual_energy = 0.0;
        int error = -1;
        ASSERT_EQ(cudaMemcpyAsync(actual.data(), df, nn * sizeof(double),
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&actual_energy, energy, sizeof(double),
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&error, status, sizeof(int),
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(error, 0);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                EXPECT_NEAR(actual[j * n + i],
                            expected[cpu::packed_index(i, j)], 1e-11)
                    << "i=" << i << " j=" << j;
        EXPECT_NEAR(actual_energy, want_energy, 1e-10);
    }
}

TEST_P(NddoTwoElectron, TwoCenterFockScalesRestrictedSpinWithoutDensityCopy) {
    for (int i = 0; i < nn; ++i)
        spin[i] = 0.5 * density[i];
    ASSERT_EQ(cudaMemcpyAsync(ds, spin.data(), nn * sizeof(double),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(df, dh, nn * sizeof(double),
                              cudaMemcpyDeviceToDevice, stream),
              cudaSuccess);
    gpu::two_center_fock(na, n, atoms, dx, dy, dz, dp, ds, df, status, stream);
    std::vector<double> expected(nn), actual(nn);
    ASSERT_EQ(cudaMemcpyAsync(expected.data(), df, nn * sizeof(double),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(df, dh, nn * sizeof(double),
                              cudaMemcpyDeviceToDevice, stream),
              cudaSuccess);
    gpu::two_center_fock(na, n, atoms, dx, dy, dz, dp, dp, df, status, stream,
                         0.5);
    ASSERT_EQ(cudaMemcpyAsync(actual.data(), df, nn * sizeof(double),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (int i = 0; i < nn; ++i)
        EXPECT_NEAR(actual[i], expected[i], 3e-12);
}

TEST_P(NddoTwoElectron, TwoCenterFockContractsBothSpinPlanes) {
    // Use the fixture's consecutive spin and core planes as distinct inputs.
    ASSERT_GE(np * 100, 2 * nn);
    ASSERT_EQ(cudaMemsetAsync(tiles, 0, 2 * nn * sizeof(double), stream),
              cudaSuccess);
    gpu::two_center_fock(na, n, atoms, dx, dy, dz, dp, ds, tiles, status,
                         stream, 1.0, true);
    std::vector<double> actual(2 * nn);
    ASSERT_EQ(cudaMemcpyAsync(actual.data(), tiles, 2 * nn * sizeof(double),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    auto zero = packed_h;
    std::fill(zero.begin(), zero.end(), 0.);
    for (int k = 0; k < 2; ++k) {
        const auto expected = cpu::NDDOFockBuilder{}.add_two_center(
            system, hx.data(), hy.data(), hz.data(), zero, packed_p,
            k ? packed_h : packed_spin);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                EXPECT_NEAR(actual[k * nn + j * n + i],
                            expected[cpu::packed_index(i, j)], 1e-11);
    }
}

INSTANTIATE_TEST_SUITE_P(AM1AndRM1, NddoTwoElectron, ::testing::Bool());
} // namespace
