#include "atomiverse/cpu/gpw/bands_dos.h"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/gpw/internal/kpoint_dos.cuh"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <vector>

namespace {
TEST(KpointDos, BandEdgesPreservesFirstTiedSpinAndPoint) {
    using namespace ATV::cuda::gpw::internal;
    // The last k has rank two. Its padded third entry is not a CBM.
    const std::vector<double> levels{-1,   -0.4, 0.3, -1,   -0.1, 0.2,
                                     -1,   -0.1, 0,   -0.1, 0.2,  1,
                                     -0.2, 0.3,  1,   -0.3, 0.4,  0};
    const std::vector<int> ranks{3, 3, 2};
    thrust::device_vector<double> eigen(levels.begin(), levels.end());
    thrust::device_vector<int> rank(ranks.begin(), ranks.end());
    thrust::device_vector<BandEdges> result(1);
    auto* d = thrust::raw_pointer_cast(result.data());
    auto* e = thrust::raw_pointer_cast(eigen.data());
    band_edges(nullptr, e, 3, 3, 3, thrust::raw_pointer_cast(rank.data()), 2, 1,
               d);
    BandEdges actual = result[0];
    double v, c;
    int vk, ck, vb, cb;
    const double gap = ATV::cpu::gpw::gap_from_spectrum(
        {{-1, -0.4, 0.3}, {-1, -0.1, 0.2}, {-1, -0.1}}, 2, v, c, vk, ck, vb,
        cb);
    EXPECT_DOUBLE_EQ(actual.vbm, v);
    EXPECT_DOUBLE_EQ(actual.cbm, c);
    EXPECT_DOUBLE_EQ(actual.cbm - actual.vbm, gap);
    EXPECT_EQ(actual.vbm_k, vk);
    EXPECT_EQ(actual.cbm_k, ck);
    EXPECT_EQ(actual.vbm_band, vb);
    EXPECT_EQ(actual.cbm_band, cb);

    // Capping alpha at its occupied count leaves only beta candidates.
    band_edges(nullptr, e, 3, 3, 2, nullptr, 2, 1, d);
    actual = result[0];
    EXPECT_DOUBLE_EQ(actual.cbm, 0.2);
    EXPECT_EQ(actual.cbm_k, 0);
    EXPECT_EQ(actual.cbm_band, 1);

    band_edges(nullptr, e, 3, 3, 2, nullptr, 2, 0, d);
    actual = result[0];
    EXPECT_DOUBLE_EQ(actual.vbm, v);
    EXPECT_EQ(actual.cbm_k, -1);
}

TEST(KpointDos, GaussianDosMatchesWeightedCappedSpectraInCapturedGraph) {
    constexpr int bins = 400;
    constexpr double sigma = 0.025;
    const std::vector<double> levels{-0.4, NAN, 4, -0.2,  0.12, 5,
                                     -0.5, NAN, 6, -0.18, 0.21, 7};
    const std::vector<double> inputs{0.25, 0.75, 0.003};
    thrust::device_vector<double> eigen(levels.begin(), levels.end());
    thrust::device_vector<double> params(inputs.begin(), inputs.end());
    thrust::device_vector<double> output(4 * bins + 3);
    thrust::device_vector<int> ranks(2, 2);
    ranks[0] = 1;
    auto* p = thrust::raw_pointer_cast(params.data());
    auto* d = thrust::raw_pointer_cast(output.data());
    cudaStream_t stream;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    for (int spins : {1, 2}) {
        const double lo = spins == 1 ? -0.55 : 0;
        const double hi = spins == 1 ? 0.3 : 0;
        ASSERT_EQ(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
        ATV::cuda::gpw::internal::gaussian_dos(
            stream, thrust::raw_pointer_cast(eigen.data()), p, spins, 2, 3, 2,
            thrust::raw_pointer_cast(ranks.data()), sigma, bins, lo, hi, p + 2,
            d, d + bins, d + 3 * bins, d + 4 * bins);
        cudaGraph_t graph;
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        cudaGraphExec_t exec;
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
        std::vector<double> actual(output.size());
        ASSERT_EQ(cudaMemcpy(actual.data(), d, actual.size() * sizeof(double),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        std::vector<double> grid, total(bins);
        const auto check = [&](int index, double expected) {
            EXPECT_NEAR(actual[index], expected,
                        std::max(1e-12, 1e-9 * std::abs(expected)))
                << index;
        };
        for (int s = 0; s < spins; ++s) {
            const auto* row = levels.data() + 6 * s;
            std::vector<double> dos;
            ATV::cpu::gpw::gaussian_dos(
                {row[0], row[3], row[4]}, {0.25, 0.75, 0.75},
                spins == 1 ? lo : -0.6, spins == 1 ? hi : 0.31, bins, sigma,
                grid, dos, 2.0 / spins);
            if (spins == 2)
                check(4 * bins + 1 + s, ATV::cpu::gpw::integrate_dos_to(
                                            grid, dos, inputs.back()));
            for (int i = 0; i < bins; ++i) {
                if (spins == 2)
                    check((s + 1) * bins + i, dos[i]);
                total[i] += dos[i];
            }
        }
        for (int i = 0; i < bins; ++i) {
            check(i, grid[i]);
            check(3 * bins + i, total[i]);
        }
        check(4 * bins,
              ATV::cpu::gpw::integrate_dos_to(grid, total, inputs.back()));
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}
} // namespace
