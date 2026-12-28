/// @file tests/support/device_surfaces.cuh
/// @brief The analytic surfaces of model_surfaces.h as a device evaluator.
#pragma once

#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

#include "model_surfaces.h"

namespace atv_test {

static __global__ void double_well_kernel(ATV::cuda::Frame f, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const auto a = f.atoms;
    const auto s = double_well(ATV::cuda::load_position(a.x, a.x_corr, i),
                               ATV::cuda::load_position(a.y, a.y_corr, i),
                               ATV::cuda::load_position(a.z, a.z_corr, i));
    ATV::cuda::store_force(a.fx, i, s.fx, f.force_fault);
    ATV::cuda::store_force(a.fy, i, s.fy, f.force_fault);
    ATV::cuda::store_force(a.fz, i, s.fz, f.force_fault);
    atomicAdd(&f.scalars->energy, s.energy);
}

/// Sum of (x^2 - 1)^2 + (y^2 + z^2)/2 over all rows.
class DeviceDoubleWell : public ATV::cuda::Potential {
  public:
    std::string name() const override { return "double_well"; }
    bool graph_capturable() const override { return true; }
    void launch(const ATV::cuda::LaunchContext& ctx) override {
        const int n = ctx.frame.n_atoms();
        double_well_kernel<<<(n + 255) / 256, 256, 0,
                             static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            ctx.frame, n);
    }
};

} // namespace atv_test
