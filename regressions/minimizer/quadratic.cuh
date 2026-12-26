#pragma once
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "quadratic.h"

namespace {
namespace gpu = ATV::cuda;

__global__ void quadratic(gpu::Frame::Atoms a, double3 spring, double* energy,
                          gpu::ForceFault* fault, const int* enabled) {
    if (enabled && !*enabled)
        return;
    const double x = gpu::load_position(a.x, a.x_corr, 0) - 5;
    const double y = gpu::load_position(a.y, a.y_corr, 0) - 5;
    const double z = gpu::load_position(a.z, a.z_corr, 0) - 5;
    gpu::add_force_owned(a.fx, 0, -spring.x * x, fault);
    gpu::add_force_owned(a.fy, 0, -spring.y * y, fault);
    gpu::add_force_owned(a.fz, 0, -spring.z * z, fault);
    *energy += 0.5 * (spring.x * x * x + spring.y * y * y + spring.z * z * z);
}

class Quadratic final : public gpu::Potential,
                        public gpu::minimizer::internal::PredicatedForce {
  public:
    explicit Quadratic(Triple spring)
        : spring_{spring[0], spring[1], spring[2]} {}
    std::string name() const override { return "quadratic"; }
    void launch(const gpu::LaunchContext& ctx) override {
        auto& f = ctx.frame;
        quadratic<<<1, 1, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            f.atoms, spring_, &f.scalars->energy, f.force_fault,
            ctx.runtime.opt.enabled);
    }

  private:
    double3 spring_;
};
} // namespace
