#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/scf/internal/cc_diis.cuh"
#include <gtest/gtest.h>
#include <limits>

#if !defined(ATV_GPU_HIP) && CUDART_VERSION >= 12040
namespace {
using namespace ATV::cuda::scf::internal;

TEST(CcDiis, MixAmplitudesRetriesSingularityAndTailOverflowAcrossWrap) {
    constexpr int n = 513;
    struct Data {
        CcDiis state;
        double errors[8 * n], history[8 * n], out[n];
    } host{}, *device;
    ASSERT_EQ(cudaSuccess, ATV::cuda::device_malloc(&device, sizeof(host)));
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));
    ASSERT_EQ(cudaSuccess,
              cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    mix_amplitudes(&device->state, n, device->errors, device->history,
                   device->out, stream);
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(stream, &graph));
    ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&exec, graph, 0));
    for (bool overflow : {false, true}) {
        host.state = {};
        host.state.count = 9;
        host.state.history = 2;
        // Slots 7 and 0 duplicate each other. With 7 removed, orthogonal
        // errors give weights .8 and .2. Collinear errors give 2 and -1.
        auto& gram = host.state.gram;
        gram[63] = gram[7] = gram[56] = gram[0] = 1;
        host.errors[7 * n] = host.errors[0] = 1;
        host.errors[n] = overflow ? 2 : 0;
        host.errors[2 * n - 1] = overflow ? 0 : 2;
        for (int i = 0; i < n; ++i) {
            host.history[7 * n + i] = 100;
            host.history[i] = 2;
            host.history[n + i] = 7;
        }
        if (overflow)
            host.history[n - 1] = std::numeric_limits<double>::max();
        ASSERT_EQ(cudaSuccess, cudaMemcpy(device, &host, sizeof(host),
                                          cudaMemcpyHostToDevice));
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(exec, stream));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(&host, device, sizeof(host),
                                          cudaMemcpyDeviceToHost));
        EXPECT_EQ(host.state.history, overflow ? 1 : 2);
        EXPECT_EQ(host.state.overflow, 0);
        for (double x : host.out)
            EXPECT_DOUBLE_EQ(x, overflow ? 7. : 3.);
    }
    host.state = {};
    host.history[0] = std::numeric_limits<double>::infinity();
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(device, &host, sizeof(host), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaGraphLaunch(exec, stream));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(&host, device, sizeof(host), cudaMemcpyDeviceToHost));
    EXPECT_EQ(host.state.overflow, 1);
    EXPECT_EQ(cudaSuccess, cudaGraphExecDestroy(exec));
    EXPECT_EQ(cudaSuccess, cudaGraphDestroy(graph));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
    EXPECT_EQ(cudaSuccess, cudaFree(device));
}
} // namespace
#endif
