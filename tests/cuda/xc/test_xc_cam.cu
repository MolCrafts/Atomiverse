/// @file cuda/xc/test_xc_cam.cu
/// @brief Six-channel CAM parity on the PySCF grid and across the ITYH switch.
#include "../../../src/cuda/xc/internal/cam_exchange.cuh"
#include "../../cpu/xc/oracle/cam_extremes.h"
#include "../../cpu/xc/oracle/libxc_parity_helpers.h"
#include "atomiverse/cpu/xc/xc_internal.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/thrust/copy.h"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/xc/xc_cam.cuh"

TEST(XcCam, XcCamGridMatchesScalarAndLibxc) {
    using namespace ATV;
    using namespace cpu::xc;
    constexpr int pins = cam_extremes::points.size();
    constexpr int n = pins + 302;
    cudaStream_t stream;
    ATV_CUDA_CHECK(cudaStreamCreate(&stream));
    double *host, *device;
    ATV_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&host),
                                  11 * n * sizeof(double)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&device, 11 * n * sizeof(double)));
    for (int i = 0; i < pins; ++i)
        for (int k = 0; k < 5; ++k)
            host[k * n + i] = cam_extremes::points[i].input[k];
    // At zero gradient a is proportional to rho_s^(-1/3).
    for (int i = pins; i < n; ++i) {
        const int offset = i - pins;
        const double center =
            offset < 151 ? 1.35 : electronic::internal::kItyhSeriesStart;
        const double a = center + (offset % 151 - 75) * 0.002;
        host[i] =
            i == pins
                ? 0
                : std::pow(
                      0.33 * std::sqrt(0.9305257363491 / (18 * std::acos(-1.0)))
                          / a,
                      3);
        host[n + i] = i == pins ? 0 : 0.2;
        host[2 * n + i] = host[3 * n + i] = host[4 * n + i] = 0;
    }
    ATV_CUDA_CHECK(cudaMemcpyAsync(device, host, 5 * n * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
    auto channel = [device](int k) {
        return std::span<double>(device + k * n, n);
    };
    electronic::XcBatch in{};
    in.rho_alpha = channel(0);
    in.rho_beta = channel(1);
    in.sigma_aa = channel(2);
    in.sigma_ab = channel(3);
    in.sigma_bb = channel(4);
    electronic::XcOutput out{};
    out.energy_density = channel(5);
    out.vrho_alpha = channel(6);
    out.vrho_beta = channel(7);
    out.vsigma_aa = channel(8);
    out.vsigma_ab = channel(9);
    out.vsigma_bb = channel(10);
    ATV::cuda::xc::xc_cam_grid(in, out, stream);
    ATV_CUDA_CHECK(cudaMemcpyAsync(host + 5 * n, device + 5 * n,
                                   6 * n * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < n; ++i) {
        SCOPED_TRACE(i);
        const XCOutput actual{host[5 * n + i], host[6 * n + i],
                              host[7 * n + i], host[8 * n + i],
                              host[9 * n + i], host[10 * n + i]};
        const auto cpu_value =
            evaluate_xc(XCType::CAMB3LYP, host[i], host[n + i], host[2 * n + i],
                        host[3 * n + i], host[4 * n + i]);
        const double rho = host[i] + host[n + i];
        atv_test::xc::compare_gga(actual, cpu_value, "CPU", rho);
        if (i < pins)
            atv_test::xc::compare_pin(actual, cam_extremes::points[i].cam,
                                      "LibXC", rho);
    }
    ATV_CUDA_CHECK(cudaFree(device));
    ATV_CUDA_CHECK(cudaFreeHost(host));
    ATV_CUDA_CHECK(cudaStreamDestroy(stream));
}

namespace {
using ATV::cuda::xc::internal::Exchange;

__global__ void ityh_samples(const double2* inputs, Exchange* outputs) {
    const auto i = threadIdx.x;
    outputs[i] = ATV::cuda::xc::internal::exchange(inputs[i].x, inputs[i].y,
                                                   {0, 1, 0.33});
}

TEST(XcCam, ExchangeMatchesStandaloneItyh) {
    constexpr auto n = cam_extremes::spins.size();
    std::array<double2, n> inputs;
    for (size_t i = 0; i < n; ++i) {
        const auto& p = cam_extremes::spins[i];
        inputs[i] = {p.input[0], p.input[1]};
    }
    thrust::device_vector<double2> device(inputs.begin(), inputs.end());
    thrust::device_vector<Exchange> outputs(n);
    ityh_samples<<<1, n>>>(thrust::raw_pointer_cast(device.data()),
                           thrust::raw_pointer_cast(outputs.data()));
    ATV_CUDA_CHECK(cudaGetLastError());
    std::array<Exchange, n> host;
    thrust::copy(outputs.begin(), outputs.end(), host.begin());
    for (size_t i = 0; i < n; ++i) {
        SCOPED_TRACE(i);
        const auto [rho, sigma] = inputs[i];
        const auto& value = host[i];
        const std::array<double, 3> actual{value.energy, value.rho,
                                           value.sigma};
        std::array<double, 3> cpu;
        ATV::cpu::xc::b88_short_range_exchange_spin(rho, sigma, 0.33, cpu[0],
                                                    cpu[1], cpu[2]);
        atv_test::xc::compare_ityh(actual, cam_extremes::spins[i].output,
                                   "LibXC", rho);
        atv_test::xc::compare_ityh(actual, cpu, "CPU", rho);
    }
}
} // namespace
