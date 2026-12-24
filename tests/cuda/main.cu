/// @file tests/cuda/main.cu
/// @brief Entry point of atv_tests_cuda: fail fast without a usable device.
///
/// Every CUDA unit test needs a device. Without one, each test would fail on
/// its own with a cryptic launch error; this main fails the process once with
/// a how-to instead. Listing (`--gtest_list_tests`, used by
/// `gtest_discover_tests` at ctest time, also on device-less hosts) never
/// touches the device. There is no skip: a registered test runs.
#include <gtest/gtest.h>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <cstdio>
#include <cstring>

namespace {

bool listing_only(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--gtest_list_tests", 18) == 0)
            return true;
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    const bool list = listing_only(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    if (!list) {
        int devices = 0;
        const cudaError_t err = cudaGetDeviceCount(&devices);
        if (err != cudaSuccess || devices < 1) {
            std::fprintf(stderr,
                         "atv_tests_cuda: no usable GPU (cudaGetDeviceCount: "
                         "%s, %d device(s)). Run it on a GPU host: "
                         "tools/devbox/atv_devbox.py run NAME -- cmake "
                         "--workflow --preset cuda-unit, or tools/gpu_job.sh; "
                         "check CUDA_VISIBLE_DEVICES and the driver "
                         "(nvidia-smi).\n",
                         err == cudaSuccess ? "ok" : cudaGetErrorString(err),
                         devices);
            return 1;
        }
    }
    return RUN_ALL_TESTS();
}
