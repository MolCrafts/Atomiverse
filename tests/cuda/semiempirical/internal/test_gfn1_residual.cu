#include "atomiverse/cuda/semiempirical/internal/gfn1_residual.cuh"
#include <gtest/gtest.h>
#include <limits>

namespace {
using ATV::Verdict;
using Residual = ATV::cuda::semiempirical::internal::SccResidual;
struct Trial {
    ATV::ConvergenceMetrics metrics{};
    int active = 1;
    Verdict vote = Verdict::Continue;
    int error = 0;
    bool more = false;
};

__global__ void finish_trials(Trial* trials) {
    auto& t = trials[threadIdx.x];
    if (t.active)
        t.more = Residual::finish(t.vote, true, 1, 2, t.error);
}

TEST(SccResidual, DevicePolicyRejectsInvalidAndRequiresStrictConvergence) {
    constexpr double tol = 1e-11, inf = std::numeric_limits<double>::infinity();
    const double inputs[] = {0.,   std::nextafter(tol, 0.),
                             tol,  std::nextafter(tol, inf),
                             -tol, std::numeric_limits<double>::quiet_NaN(),
                             inf,  -inf,
                             0.,   -tol};
    constexpr int count = std::size(inputs);
    Trial host[count]{};
    for (int i = 0; i < count; ++i)
        host[i].metrics.residual = inputs[i];
    host[8].active = 0;
    host[9].error = -2;
    Trial* d = nullptr;
    ASSERT_EQ(cudaMalloc(&d, sizeof(host)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d, host, sizeof(host), cudaMemcpyHostToDevice),
              cudaSuccess);
    auto policy = Residual(tol).device_policy();
    for (int i = 0; i < count; ++i)
        policy(&d[i].metrics, 0, &d[i].active, &d[i].vote, nullptr);
    finish_trials<<<1, count>>>(d);
    ASSERT_EQ(cudaMemcpy(host, d, sizeof(host), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaFree(d), cudaSuccess);
    for (int i = 0; i < count; ++i) {
        SCOPED_TRACE(i);
        const auto& t = host[i];
        if (!t.active) {
            EXPECT_EQ(t.vote, Verdict::Continue);
            continue;
        }
        if (i < 4) {
            EXPECT_EQ(t.vote, i < 2 ? Verdict::Converged : Verdict::Continue);
            EXPECT_EQ(t.error, 0);
            EXPECT_EQ(t.more, i >= 2);
        } else {
            EXPECT_EQ(t.vote, Verdict::Stop);
            EXPECT_EQ(t.error, i == 9 ? -2 : -5);
            EXPECT_FALSE(t.more);
        }
    }
}
} // namespace
