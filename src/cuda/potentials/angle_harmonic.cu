/// @file cuda/potentials/angle_harmonic.cu
/// @brief CUDA AngleHarmonic — V = K(θ − θ₀)² (kernel + class).

#include "atomiverse/core/internal/angle_harmonic.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "internal/harmonic_angle.cuh"
#include "internal/topology_types.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>

namespace ATV::cuda
{

struct AngleHarmonic::State
{
    force_t* d_K = nullptr;
    force_t* d_theta0 = nullptr; // in radians
};

AngleHarmonic::AngleHarmonic(std::vector<double> K, std::vector<double> theta0)
    : K_(std::move(K)), theta0_(std::move(theta0)), state_(std::make_unique<State>())
{
    ATV::internal::validate_angle_harmonic(K_, theta0_);
}

AngleHarmonic::~AngleHarmonic() = default;
AngleHarmonic::AngleHarmonic(AngleHarmonic&&) noexcept = default;
AngleHarmonic& AngleHarmonic::operator=(AngleHarmonic&&) noexcept = default;

void AngleHarmonic::build(const BuildContext& ctx)
{
    int nt = static_cast<int>(K_.size());
    internal::require_topology_types(name().c_str(), ctx.frame.angles.type, ctx.frame.n_angles(), nt);
    const std::vector<force_t> theta0_dev(theta0_.begin(), theta0_.end());
    const std::vector<force_t> K_dev(K_.begin(), K_.end());

    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&state_->d_K, nt * sizeof(force_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&state_->d_theta0, nt * sizeof(force_t)));
    ATV_CUDA_CHECK(cudaMemcpy(state_->d_K, K_dev.data(), nt * sizeof(force_t), cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpy(state_->d_theta0, theta0_dev.data(), nt * sizeof(force_t), cudaMemcpyHostToDevice));
}

void AngleHarmonic::compute(const LaunchContext& ctx)
{
    internal::launch_harmonic_angle<false>(ctx, state_->d_K, state_->d_theta0);
}

void AngleHarmonic::destroy(const DestroyContext& /*ctx*/)
{
    cudaFree(state_->d_K);
    cudaFree(state_->d_theta0);
    *state_ = {};
}

} // namespace ATV::cuda
