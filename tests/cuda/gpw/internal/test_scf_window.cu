#include "../../../../src/cuda/gpw/internal/scf_window.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include <gtest/gtest.h>
#include <string>

namespace {
using ATV::cuda::gpw::internal::ScfControl;
using ATV::cuda::gpw::internal::ScfWindow;

TEST(ScfWindow, AcquireStopsAfterFirstTerminalPublication) {
    cudaStream_t stream;
    ATV_CUDA_CHECK(cudaStreamCreate(&stream));
    ScfControl* state;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&state, sizeof(ScfControl)));
    for (int stop : {1, 2, 3, 7}) {
        ScfWindow window(stream);
        int submitted = 0;
        while (submitted < stop + ScfWindow::capacity && window.acquire()) {
            ++submitted;
            // Later submissions deliberately report Continue to test stickiness.
            ATV_CUDA_CHECK(cudaMemsetAsync(&state->enabled, submitted != stop,
                                           sizeof(int), stream));
            window.submit(state, nullptr);
        }
        EXPECT_GE(submitted, stop);
        EXPECT_LT(submitted, stop + ScfWindow::capacity);
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        window.finish();
        EXPECT_FALSE(window.acquire());
    }
    ATV_CUDA_CHECK(cudaFree(state));
    ATV_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST(ScfWindow, FinishDrainsShortTraceAfterSlotReuse) {
    using ATV::cuda::gpw::internal::ScfTrace;
    struct Batch {
        ScfControl state{};
        ScfTrace rows[ScfWindow::chunk]{};
    } host{}, *device;
    cudaStream_t stream;
    ATV_CUDA_CHECK(cudaStreamCreate(&stream));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&device, sizeof(Batch)));
    {
        ScfWindow window(stream);
        testing::internal::CaptureStderr();
        constexpr int budget = ScfWindow::capacity * ScfWindow::chunk + 1;
        for (int i = 0; i < budget; ++i) {
            host.rows[i % ScfWindow::chunk].energy = i;
            host.state.trace_count = i + 1;
            host.state.enabled = i + 1 < budget;
            if ((i + 1) % ScfWindow::chunk && i + 1 < budget)
                continue;
            EXPECT_TRUE(window.acquire());
            ATV_CUDA_CHECK(cudaMemcpyAsync(device, &host, sizeof(host),
                                           cudaMemcpyHostToDevice, stream));
            window.submit(&device->state, device->rows);
        }
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        window.finish();
        EXPECT_FALSE(window.acquire());
        const auto text = testing::internal::GetCapturedStderr();
        std::size_t pos = 0;
        for (int i = 0; i < budget; ++i) {
            const auto line =
                text.find("E=" + std::to_string(i) + ".0000000000", pos);
            ASSERT_NE(line, std::string::npos);
            pos = line + 1;
        }
        EXPECT_EQ(text.find("E=", pos), std::string::npos);
    }
    ATV_CUDA_CHECK(cudaFree(device));
    ATV_CUDA_CHECK(cudaStreamDestroy(stream));
}
} // namespace
