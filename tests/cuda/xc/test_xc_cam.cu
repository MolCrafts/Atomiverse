/// @file cuda/xc/test_xc_cam.cu
/// @brief Six-channel CAM parity on the PySCF grid and across the ITYH switch.
#include "../../cpu/xc/oracle/cam_extremes.h"
#include "../../cpu/xc/oracle/libxc_parity_helpers.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/xc/xc_cam.cuh"

TEST(XcCam, XcCamGridMatchesScalarAndLibxc) {
    using namespace ATV;
    using namespace cpu::xc;
    constexpr int pins = cam_extremes::points.size();
    constexpr int n = pins + 151;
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
        const double a = 1.35 + (i - pins - 75) * 0.002;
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
