/// @file tests/core/test_csvr.cu
/// @brief Check the device rescaling factor against host and analytic values.
#include <algorithm>
#include <iterator>

#include "atomiverse/cuda/device/error.cuh"
#include "core/csvr_helpers.h"

namespace {
__global__ void evaluate_draws(const atv_test::CsvrCase* draws,
                               double* results) {
    results[threadIdx.x] = draws[threadIdx.x].alpha2();
}
} // namespace

TEST(Csvr, CsvrAlpha2MatchesHostAndShiftedGaussianNorm) {
    constexpr auto count = std::size(atv_test::csvr_cases);
    atv_test::CsvrCase* draws;
    double* results;
    ATV_CUDA_CHECK(cudaMallocManaged(&draws, sizeof(atv_test::csvr_cases)));
    ATV_CUDA_CHECK(cudaMallocManaged(&results, count * sizeof(double)));
    std::copy_n(atv_test::csvr_cases, count, draws);
    evaluate_draws<<<1, count>>>(draws, results);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    for (size_t i = 0; i < count; ++i) {
        draws[i].check(results[i]);
        EXPECT_NEAR(results[i], draws[i].alpha2(), 1e-9 * draws[i].alpha2());
    }
    ATV_CUDA_CHECK(cudaFree(results));
    ATV_CUDA_CHECK(cudaFree(draws));
}
