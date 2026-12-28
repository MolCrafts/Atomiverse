/// @file tests/cuda/main.cu
/// @brief Entry point of atv_tests_cuda: fail fast without the devices the
///        build was configured for.
///
/// Every CUDA unit test needs a device, and the build declares how many its
/// test hosts have (`ATV_TEST_GPUS`, which registers the `*On<N>Gpus`
/// tests). With fewer, each test would fail on its own with a cryptic launch
/// error; this main fails the process once with a how-to instead. Listing
/// (`--gtest_list_tests`, used by `gtest_discover_tests` at ctest time, also
/// on device-less hosts) never touches the device. There is no skip: a
/// registered test runs.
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
        if (err != cudaSuccess || devices < ATV_TEST_GPUS) {
            std::fprintf(stderr,
                         "atv_tests_cuda: built for hosts with %d GPU(s) "
                         "(ATV_TEST_GPUS), found %d (cudaGetDeviceCount: %s). "
                         "Run it on such a host: "
                         "benchmarks/framework/devbox/atv_devbox.py "
                         "run NAME -- cmake --workflow --preset cuda-unit, or "
                         ".agents/skills/atomiverse-cluster/gpu_job.sh; "
                         "reconfigure with "
                         "-DATV_TEST_GPUS=<count> for another host; check "
                         "CUDA_VISIBLE_DEVICES and the driver (nvidia-smi).\n",
                         ATV_TEST_GPUS, devices,
                         err == cudaSuccess ? "ok" : cudaGetErrorString(err));
            return 1;
        }
    }
    return RUN_ALL_TESTS();
}
