/// @file cuda/minimize/fire.cu
/// @brief Bitzek et al., PRL 97, 170201 (2006), with the CPU FIRE cold start.
#include "atomiverse/core/minimize/internal/step_parameters.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/minimize/fire.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"

namespace ATV::cuda::minimizer
{
namespace internal
{
struct FireState
{
    mixed_t dt = 0, alpha = 0;
    BigInt positive = 0;
    mixed_t retain = 0, scale = 0;
    acc_t dots[3]{};
};
} // namespace internal

namespace
{
using internal::FireState;

__global__ void fire_dots(Frame::Atoms a, const mixed_t* velocity, FireState* state, const int* fixed, int n,
                          const int* enabled)
{
    if (enabled && !*enabled)
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    ::cuda::std::array<acc_t, 3> dots{};
    // Reaction forces stay on the frame but contribute zero to the mix.
    if (i < n && (!fixed || !fixed[i]))
    {
        const acc_t f[] = {decode_force<acc_t>(a.fx[i]), decode_force<acc_t>(a.fy[i]), decode_force<acc_t>(a.fz[i])};
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            const acc_t v = velocity[c * n + i];
            dots[0] += f[c] * v;
            dots[1] += v * v;
            dots[2] += f[c] * f[c];
        }
    }
    using Reduce = cub::BlockReduce<decltype(dots), kDefaultBlock>;
    __shared__ Reduce::TempStorage scratch;
    const auto sum = Reduce(scratch).Reduce(dots, SumComponents<acc_t, 3>{});
    if (threadIdx.x == 0)
    {
#pragma unroll
        for (int c = 0; c < 3; ++c)
            atomicAdd(&state->dots[c], sum[c]);
    }
}

__global__ void adapt(FireState* state, int n_min, mixed_t dt_max, mixed_t inc, mixed_t dec, mixed_t alpha0,
                      mixed_t decay, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    auto& s = *state;
    const auto [power, speed2, force2] = s.dots;
    // This single thread owns the sums between successive reductions.
    s.dots[0] = s.dots[1] = s.dots[2] = 0;
    const acc_t speed = sqrt(speed2);
    constexpr acc_t eps = 1e-30;
    s.retain = 1;
    s.scale = 0;
    if (power > 0 && speed > eps)
    {
        // Mix with this move's alpha, then kick with the updated timestep.
        const acc_t force = sqrt(force2);
        if (force > eps)
        {
            s.retain = 1 - s.alpha;
            s.scale = s.alpha * speed / force;
        }
        if (++s.positive > n_min)
        {
            s.dt = fmin(s.dt * inc, dt_max);
            s.alpha *= decay;
        }
    }
    else
    {
        s.positive = 0;
        s.alpha = alpha0;
        if (speed > eps)
        {
            s.retain = 0;
            s.dt *= dec;
        }
    }
}

__global__ void fire_step(Frame::Atoms a, ForceFault* fault, BigInt step, Box box, mixed_t* velocity, mixed_t* previous,
                          const FireState* state, mixed_t cap, const int* fixed, int n, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (fixed && fixed[i]) || !forces_consumable(fault, a.tag, step))
        return;
    mixed_t pos[] = {load_position(a.x, a.x_corr, i), load_position(a.y, a.y_corr, i), load_position(a.z, a.z_corr, i)};
    const mixed_t f[] = {decode_force<mixed_t>(a.fx[i]), decode_force<mixed_t>(a.fy[i]),
                         decode_force<mixed_t>(a.fz[i])};
    mixed_t dx[3];
    mixed_t norm2 = 0;
#pragma unroll
    for (int c = 0; c < 3; ++c)
    {
        const int j = c * n + i;
        previous[j] = pos[c];
        mixed_t v = state->retain * velocity[j] + state->scale * f[c];
        v += state->dt * f[c];
        velocity[j] = v;
        dx[c] = state->dt * v;
        norm2 += dx[c] * dx[c];
    }
    const mixed_t length = sqrt(norm2);
    const mixed_t scale = cap > 0 && length > cap ? cap / length : static_cast<mixed_t>(1);
#pragma unroll
    for (int c = 0; c < 3; ++c)
        pos[c] += scale * dx[c];
    box.current().wrap_position(pos[0], pos[1], pos[2], a.image ? a.image + 3 * i : nullptr);
    store_position(a.x, a.x_corr, i, pos[0]);
    store_position(a.y, a.y_corr, i, pos[1]);
    store_position(a.z, a.z_corr, i, pos[2]);
}
} // namespace

void FIRE::set_timestep(double dt0, std::optional<double> dt_max)
{
    ATV::minimizer::internal::require_fire_timestep(dt0, dt_max.value_or(10 * dt0));
    dt0_ = dt0;
    dt_max_ = dt_max;
}

void FIRE::set_acceleration(int n_min, double f_inc, double f_dec)
{
    ATV::minimizer::internal::require_fire_acceleration(n_min, f_inc, f_dec);
    n_min_ = n_min;
    f_inc_ = f_inc;
    f_dec_ = f_dec;
}

void FIRE::set_velocity_mixing(double alpha0, double f_alpha)
{
    ATV::minimizer::internal::require_fire_mixing(alpha0, f_alpha);
    alpha0_ = alpha0;
    f_alpha_ = f_alpha;
}

void FIRE::set_max_step(std::optional<double> max_step)
{
    ATV::minimizer::internal::require_max_step("FIRE", max_step);
    max_step_ = max_step;
}

void FIRE::build(const BuildContext& ctx)
{
    const int n = ctx.frame.n_atoms();
    const auto bytes = 3ULL * n * sizeof(mixed_t);
    step_ = 0;
    history_.clear();
    history_.reserve(2);
    ATV_CUDA_CHECK(device_malloc(&velocity_, bytes));
    ATV_CUDA_CHECK(device_malloc(&previous_, bytes));
    ATV_CUDA_CHECK(device_malloc(&state_, sizeof(FireState)));
    ATV_CUDA_CHECK(cudaMemset(velocity_, 0, bytes));
    const FireState initial{.dt = static_cast<mixed_t>(dt0_), .alpha = static_cast<mixed_t>(alpha0_)};
    ATV_CUDA_CHECK(cudaMemcpy(state_, &initial, sizeof(initial), cudaMemcpyHostToDevice));
    conv_.build(n);
}

void FIRE::launch(const LaunchContext& ctx)
{
    if (ctx.at(ATV::minimizer::Phase::convergence_check))
    {
        conv_.measure(ctx, previous_, step_, history_);
        // FIRE exposes only the latest maximum, never a trajectory.
        if (auto* batch = ctx.runtime.opt.batch)
        {
            batch->trace = nullptr;
        }
        else
        {
            history_.clear();
        }
        return;
    }
    if (!ctx.at(ATV::minimizer::Phase::search_direction))
        return;
    auto* const stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const auto& frame = ctx.frame;
    const int n = frame.n_atoms();
    const int grid = grid_size(n);
    fire_dots<<<grid, kDefaultBlock, 0, stream>>>(frame.atoms, velocity_, state_, ctx.runtime.opt.fixed, n,
                                                  ctx.runtime.opt.enabled);
    adapt<<<1, 1, 0, stream>>>(state_, n_min_, dt_max(), f_inc_, f_dec_, alpha0_, f_alpha_, ctx.runtime.opt.enabled);
    fire_step<<<grid, kDefaultBlock, 0, stream>>>(frame.atoms, frame.force_fault, ctx.step, ctx.runtime.host_box,
                                                  velocity_, previous_, state_, max_step_.value_or(0),
                                                  ctx.runtime.opt.fixed, n, ctx.runtime.opt.enabled);
    ++step_;
}

void FIRE::destroy(const DestroyContext& /*ctx*/)
{
    cudaFree(velocity_);
    cudaFree(previous_);
    cudaFree(state_);
    velocity_ = previous_ = nullptr;
    state_ = nullptr;
    conv_.destroy();
}
} // namespace ATV::cuda::minimizer
