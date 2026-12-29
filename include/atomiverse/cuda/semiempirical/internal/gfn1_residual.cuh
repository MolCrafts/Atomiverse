/// @brief GFN1 shell charge convergence and terminal status.
#pragma once
#include "atomiverse/cuda/component/criterion.cuh"
#include "atomiverse/cuda/driver/internal/device_verdict.cuh"
#include <cmath>

namespace ATV::cuda::semiempirical::internal
{
struct ResidualThreshold
{
    double tolerance;
    __host__ __device__ Verdict operator()(double residual) const
    {
        if (!std::isfinite(residual) || residual < 0)
            return Verdict::Stop;
        return residual < tolerance ? Verdict::Converged : Verdict::Continue;
    }
};

class SccResidual final : public cuda::Criterion
{
    ResidualThreshold threshold_;

  public:
    explicit SccResidual(double tolerance) : threshold_{tolerance} {}
    [[nodiscard]] std::string name() const override { return "scc_residual"; }
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    Verdict verdict(const LoopState& state) override;
    [[nodiscard]] DevicePolicy device_policy() const override;

    // The graph terminates for both success and failure. Retrieval uses
    // the first error to decide whether it can publish the result.
    __device__ static bool finish(Verdict vote, bool required, int iterations, int budget, int& error)
    {
        driver::internal::DeviceVerdict decision;
        decision.stopped = error != 0;
        decision.add(0, vote, required);
        const auto result = decision.result();
        if (!error && result == Verdict::Stop)
            error = -5;
        if (result == Verdict::Continue && iterations >= budget)
            error = -4;
        return (error == 0) && result == Verdict::Continue;
    }
};
} // namespace ATV::cuda::semiempirical::internal
