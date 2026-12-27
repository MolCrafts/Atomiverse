#include "../../../../src/cuda/xc/internal/blyp.cuh"
#include "../../../cpu/xc/oracle/libxc_parity_helpers.h"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/device/error.cuh"

namespace {
using namespace ATV::cuda::xc::internal;
__global__ void evaluate(const double2* points, RestrictedBlyp* results) {
    const auto p = points[threadIdx.x];
    results[threadIdx.x] = blyp(p.x, p.y);
}

TEST(Blyp, BlypMatchesRestrictedCpuChannels) {
    using namespace ATV::cpu::xc;
    using atv_test::xc::expect_channel;
    constexpr double2 points[] = {{0, 0},     {0.8, 0},     {0.4, 0.01},
                                  {0.2, 0.3}, {1e-4, 1e-9}, {1e-6, 1e-12}};
    thrust::device_vector<double2> input(std::begin(points), std::end(points));
    thrust::device_vector<RestrictedBlyp> output(input.size());
    evaluate<<<1, std::size(points)>>>(input.data().get(), output.data().get());
    ATV_CUDA_CHECK(cudaGetLastError());
    for (size_t i = 0; i < input.size(); ++i) {
        const auto [rho, sigma] = points[i];
        SCOPED_TRACE(rho);
        const double s = sigma / 4;
        const auto ref = evaluate_xc(XCType::BLYP, rho / 2, rho / 2, s, s, s);
        const RestrictedBlyp got = output[i];
        expect_channel(got.energy, ref.energy_density, "energy", "BLYP");
        expect_channel(got.vrho, ref.vrho_alpha, "vrho", "BLYP");
        expect_channel(got.vsigma,
                       (ref.vsigma_aa + ref.vsigma_ab + ref.vsigma_bb) / 4,
                       "vsigma", "BLYP");
    }
}
} // namespace
