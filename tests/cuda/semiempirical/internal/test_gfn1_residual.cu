#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cuda/semiempirical/internal/gfn1_residual.cuh"
#include <gtest/gtest.h>
#include <limits>

namespace {
using ATV::Verdict;
using Residual = ATV::cuda::semiempirical::internal::SccResidual;
struct Trial {
    ATV::ConvergenceMetrics metrics{};
    int iterations = 1;
    int active = 1;
    Verdict vote = Verdict::Continue;
    Verdict unmasked = Verdict::Continue;
    int error = 0;
    bool more = false;
};

__global__ void finish_trials(Trial* trials) {
    auto& t = trials[threadIdx.x];
    if (t.active)
        t.more = Residual::finish(t.vote, true, t.iterations, 2, t.error);
}

TEST(SccResidual, DevicePolicyRejectsInvalidAndRequiresStrictConvergence) {
    constexpr double tol = 1e-11, inf = std::numeric_limits<double>::infinity();
    const double inputs[] = {0.,   std::nextafter(tol, 0.),
                             tol,  std::nextafter(tol, inf),
                             -tol, std::numeric_limits<double>::quiet_NaN(),
                             inf,  -inf,
                             0.,   -tol,
                             tol,  0.,
                             tol};
    constexpr int count = std::size(inputs);
    Trial host[count]{};
    for (int i = 0; i < count; ++i)
        host[i].metrics.residual = inputs[i];
    host[8].active = 0;
    host[9].error = -2;
    host[10].iterations = 2; // Equality exhausts the budget.
    host[11].iterations = 2; // Convergence on the last iteration succeeds.
    host[12].iterations = 2;
    host[12].error = -2; // Budget exhaustion must preserve the first error.
    constexpr int errors[] = {0, 0, 0, 0, -5, -5, -5, -5, 0, -2, -4, 0, -2};
    static_assert(std::size(errors) == count);
    Trial* d = nullptr;
    ASSERT_EQ(cudaMalloc(&d, sizeof(host)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d, host, sizeof(host), cudaMemcpyHostToDevice),
              cudaSuccess);
    auto policy = Residual(tol).device_policy();
    for (int i = 0; i < count; ++i) {
        policy(&d[i].metrics, 0, &d[i].active, &d[i].vote, nullptr);
        policy(&d[i].metrics, 0, nullptr, &d[i].unmasked, nullptr);
    }
    finish_trials<<<1, count>>>(d);
    ASSERT_EQ(cudaMemcpy(host, d, sizeof(host), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaFree(d), cudaSuccess);
    for (int i = 0; i < count; ++i) {
        SCOPED_TRACE(i);
        const auto& t = host[i];
        ATV::cpu::semiempirical::internal::SccResidual cpu(inputs[i], tol);
        Verdict expected = Verdict::Stop;
        try {
            expected = cpu.accepts() ? Verdict::Converged : Verdict::Continue;
        } catch (const std::runtime_error&) {
            // The device reports the CPU exception as a terminal vote.
            EXPECT_FALSE(std::isfinite(inputs[i]) && inputs[i] >= 0);
        }
        EXPECT_EQ(t.unmasked, expected);
        if (!t.active) {
            EXPECT_EQ(t.vote, Verdict::Continue);
            EXPECT_EQ(t.error, 0);
            EXPECT_FALSE(t.more);
            continue;
        }
        EXPECT_EQ(t.vote, expected);
        EXPECT_EQ(t.error, errors[i]);
        EXPECT_EQ(t.more, !errors[i] && expected == Verdict::Continue);
    }
}

TEST(SccResidual, DevicePolicyRequiresSecondEnergyAndBothThresholds) {
    constexpr double tol = 1e-8, inf = std::numeric_limits<double>::infinity();
    Trial host[4]{};
    host[0].metrics.energy_change = inf; // No previous iterate.
    host[1].metrics.energy_change = tol;
    host[2].metrics.energy_change = std::nextafter(tol, 0.);
    host[3].metrics.residual = tol;
    Trial* d = nullptr;
    ASSERT_EQ(cudaMalloc(&d, sizeof(host)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d, host, sizeof(host), cudaMemcpyHostToDevice),
              cudaSuccess);
    auto policy = Residual(tol, tol).device_policy();
    for (int i = 0; i < 4; ++i)
        policy(&d[i].metrics, 0, nullptr, &d[i].vote, nullptr);
    ASSERT_EQ(cudaMemcpy(host, d, sizeof(host), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaFree(d), cudaSuccess);
    EXPECT_EQ(host[0].vote, Verdict::Continue);
    EXPECT_EQ(host[1].vote, Verdict::Continue);
    EXPECT_EQ(host[2].vote, Verdict::Converged);
    EXPECT_EQ(host[3].vote, Verdict::Continue);
}
} // namespace
