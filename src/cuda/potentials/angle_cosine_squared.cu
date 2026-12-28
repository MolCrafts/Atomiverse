#include "atomiverse/core/internal/angle_cosine_squared.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/potentials/angle_cosine_squared.cuh"
#include "internal/harmonic_angle.cuh"
#include "internal/topology_types.cuh"
#include <cmath>

namespace ATV::cuda
{
struct AngleCosineSquared::State
{
    std::vector<force_t> coefficients;
    force_t* device = nullptr;
    int types = 0;
    State() = default;
    ~State()
    {
        if (device)
            cudaFree(device);
    }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
};

AngleCosineSquared::AngleCosineSquared(std::vector<double> K, const std::vector<double>& theta0)
    : state_(std::make_unique<State>())
{
    ATV::internal::validate_angle_cosine_squared(K, theta0);
    state_->types = static_cast<int>(K.size());
    auto& table = state_->coefficients;
    table.reserve(2 * K.size());
    table.insert(table.end(), K.begin(), K.end());
    for (double theta : theta0)
        table.push_back(static_cast<force_t>(std::cos(theta)));
}
AngleCosineSquared::~AngleCosineSquared() = default;
AngleCosineSquared::AngleCosineSquared(AngleCosineSquared&&) noexcept = default;
AngleCosineSquared& AngleCosineSquared::operator=(AngleCosineSquared&&) noexcept = default;

void AngleCosineSquared::build(const BuildContext& ctx)
{
    internal::require_topology_types(name().c_str(), ctx.frame.angles.type, ctx.frame.n_angles(), state_->types);
    const auto bytes = state_->coefficients.size() * sizeof(force_t);
    ATV_CUDA_CHECK(device_malloc(&state_->device, bytes));
    ATV_CUDA_CHECK(cudaMemcpy(state_->device, state_->coefficients.data(), bytes, cudaMemcpyHostToDevice));
}

void AngleCosineSquared::launch(const LaunchContext& ctx)
{
    const auto* K = state_->device;
    const int n = state_->types;
    internal::launch_harmonic_angle<false, true>(ctx, K, K + n);
}

void AngleCosineSquared::destroy(const DestroyContext& /*ctx*/)
{
    ATV_CUDA_CHECK(cudaFree(state_->device));
    state_->device = nullptr;
}
} // namespace ATV::cuda
