#include "../../../../src/cuda/gpw/internal/scf_window.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include <gtest/gtest.h>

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
} // namespace
