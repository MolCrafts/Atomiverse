#pragma once

#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"

namespace ATV::python
{

// Preserve A across the accumulator resets. Only retrieval reads it on host.
class CudaEndpointEnergy final : public cuda::Component
{
  public:
    explicit CudaEndpointEnergy(double& result) : result_(result) {}
    [[nodiscard]] std::string name() const override { return "endpoint_energy"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void build(const cuda::BuildContext& /*ctx*/) override
    {
        ATV_CUDA_CHECK(cuda::device_malloc(&saved_, sizeof(double)));
    }
    void launch(const cuda::LaunchContext& ctx) override
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(saved_, &ctx.frame.scalars->energy, sizeof(double), cudaMemcpyDeviceToDevice,
                                       static_cast<cudaStream_t>(ctx.runtime.stream)));
    }
    void on_retrieve(const cuda::BuildContext& /*ctx*/) override
    {
        ATV_CUDA_CHECK(cudaMemcpy(&result_, saved_, sizeof(double), cudaMemcpyDeviceToHost));
    }
    void destroy(const cuda::DestroyContext& /*ctx*/) override
    {
        ATV_CUDA_CHECK(cudaFree(saved_));
        saved_ = nullptr;
    }

  private:
    double& result_;
    double* saved_ = nullptr;
};

} // namespace ATV::python
