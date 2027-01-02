/// @file cuda/dynamics/langevin_middle.cu
/// @brief Kernels of the middle-scheme Langevin integrator.

#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/internal/masses.h"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/dynamics/langevin_middle.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/curand_kernel.h>
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ATV::cuda::md
{

namespace
{

// Three unit normals in integration precision. Eight 32-bit outputs are
// reserved for each step.
__device__ __forceinline__ void unit_normals(std::uint64_t seed, std::int64_t tag, long long step, mixed_t (&g)[3])
{
    curandStatePhilox4_32_10_t state;
    // The window after those of initialization, Brownian and FixLangevin.
    curand_init(seed, static_cast<unsigned long long>(tag), (3ull << 62) + 8ull * static_cast<unsigned long long>(step),
                &state);
    if constexpr (std::is_same_v<mixed_t, float>)
    {
        const float4 z = curand_normal4(&state);
        g[0] = z.x;
        g[1] = z.y;
        g[2] = z.z;
    }
    else
    {
        const double2 xy = curand_normal2_double(&state);
        const double2 zw = curand_normal2_double(&state);
        g[0] = xy.x;
        g[1] = xy.y;
        g[2] = zw.x;
    }
}

/// Normals of one row, with the tag they were drawn for.
struct RowNormals
{
    mixed_t g[3];
    std::int64_t tag;
};

/// The step and the number of rows that all `RowNormals` belong to. The seed
/// is fixed for the integrator that owns them.
struct NormalsStamp
{
    long long step = -1;
    int rows = 0;
};

/// @brief Draw the normals of the next step.
__global__ void draw_normals(RowNormals* __restrict__ normals, NormalsStamp* __restrict__ stamp,
                             const std::int64_t* __restrict__ tag, const long long* step_ptr, long long host_step,
                             std::uint64_t seed, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long next = current_step(step_ptr, host_step) + 1;
    // The drift runs after this kernel, never beside it.
    if (i == 0)
        *stamp = {next, n};
    if (i >= n)
        return;
    RowNormals row;
    row.tag = tag[i];
    unit_normals(seed, row.tag, next, row.g);
    normals[i] = row;
}

__global__ void drift_and_thermalize(pos_t* __restrict__ x, pos_t* __restrict__ y, pos_t* __restrict__ z,
                                     pos_t* __restrict__ xc, pos_t* __restrict__ yc, pos_t* __restrict__ zc,
                                     mixed_t* __restrict__ vx, mixed_t* __restrict__ vy, mixed_t* __restrict__ vz,
                                     const mixed_t* __restrict__ mass, ImageInt* __restrict__ image, ForceFault* fault,
                                     const std::int64_t* __restrict__ tag, const long long* step_ptr,
                                     long long host_step, cuda::Box box, mixed_t half_dt, mixed_t decay, mixed_t noise,
                                     std::uint64_t seed, const RowNormals* __restrict__ normals,
                                     const NormalsStamp* __restrict__ stamp, int n)
{
    if (!forces_consumable(fault, tag, step_ptr, host_step))
        return;
    box = box.current();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Zero mass: a virtual site, placed from its parents (`check_frame`).
    if (i >= n || mass[i] == 0)
        return;
    const long long step = current_step(step_ptr, host_step);
    RowNormals row;
    row.tag = tag[i];
    // Normals depend on seed, tag and step alone, so equal stamps prove that
    // the prepared ones are those this row would draw.
    if (normals && stamp->step == step && i < stamp->rows && normals[i].tag == row.tag)
    {
        row = normals[i];
    }
    else
    {
        unit_normals(seed, row.tag, step, row.g);
    }
    const auto& g = row.g;
    const mixed_t amplitude = noise * rsqrt(mass[i]);
    const mixed_t ux = decay * vx[i] + amplitude * g[0];
    const mixed_t uy = decay * vy[i] + amplitude * g[1];
    const mixed_t uz = decay * vz[i] + amplitude * g[2];
    mixed_t px = load_position(x, xc, i) + half_dt * (vx[i] + ux);
    mixed_t py = load_position(y, yc, i) + half_dt * (vy[i] + uy);
    mixed_t pz = load_position(z, zc, i) + half_dt * (vz[i] + uz);
    vx[i] = ux;
    vy[i] = uy;
    vz[i] = uz;
    box.wrap_position(px, py, pz, image ? image + 3 * i : nullptr);
    store_position(x, xc, i, px);
    store_position(y, yc, i, py);
    store_position(z, zc, i, pz);
}

__global__ void kick(mixed_t* __restrict__ vx, mixed_t* __restrict__ vy, mixed_t* __restrict__ vz,
                     const fixed_t* __restrict__ fx, const fixed_t* __restrict__ fy, const fixed_t* __restrict__ fz,
                     const mixed_t* __restrict__ mass, ForceFault* fault, const std::int64_t* __restrict__ tag,
                     const long long* step_ptr, long long host_step, mixed_t impulse, int n)
{
    if (!forces_consumable(fault, tag, step_ptr, host_step))
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || mass[i] == 0)
        return;
    const mixed_t scale = impulse / mass[i];
    vx[i] += scale * decode_force<mixed_t>(fx[i]);
    vy[i] += scale * decode_force<mixed_t>(fy[i]);
    vz[i] += scale * decode_force<mixed_t>(fz[i]);
}

} // namespace

struct LangevinMiddle::Prepared
{
    thrust::device_vector<RowNormals> normals;
    thrust::device_vector<NormalsStamp> stamp;
};

LangevinMiddle::~LangevinMiddle() = default;
LangevinMiddle::LangevinMiddle(LangevinMiddle&&) noexcept = default;
LangevinMiddle& LangevinMiddle::operator=(LangevinMiddle&&) noexcept = default;

LangevinMiddle::LangevinMiddle(double dt, double temperature, double damp, std::uint32_t seed)
    : dt_(dt), temperature_(temperature), damp_(damp), seed_(seed)
{
    if (!(dt > 0) || !std::isfinite(dt))
        throw std::invalid_argument("cuda::md::LangevinMiddle: dt must be finite and > 0");
    if (!(temperature >= 0) || !std::isfinite(temperature))
        throw std::invalid_argument("cuda::md::LangevinMiddle: temperature must be finite and >= 0");
    if (!(damp > 0) || !std::isfinite(damp))
        throw std::invalid_argument("cuda::md::LangevinMiddle: damp must be finite and > 0");
}

void LangevinMiddle::check_frame(const cpu::Frame& frame, int massless_sites) const
{
    cpu::md::internal::require_masses(frame, massless_sites, "LangevinMiddle");
}

void LangevinMiddle::build(const BuildContext& ctx)
{
    auto prepared = std::make_unique<Prepared>();
    prepared->normals.resize(static_cast<std::size_t>(ctx.frame.capacity()));
    prepared->stamp.assign(1, NormalsStamp{});
    prepared_ = std::move(prepared);
}

std::size_t LangevinMiddle::memory_bytes() const
{
    return prepared_ ? prepared_->normals.size() * sizeof(RowNormals) + sizeof(NormalsStamp) : 0;
}

void LangevinMiddle::prepare_next_step(const LaunchContext& ctx)
{
    const int n = std::min(ctx.frame.n_atoms(), static_cast<int>(prepared_->normals.size()));
    const int block = cuda::kIndependentBlock;
    draw_normals<<<cuda::grid_size(n, block), block, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
        prepared_->normals.data().get(), prepared_->stamp.data().get(), ctx.frame.atoms.tag, ctx.runtime.device_step,
        static_cast<long long>(ctx.step), seed_, n);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void LangevinMiddle::launch(const LaunchContext& ctx)
{
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    const auto& a = frame.atoms;
    const auto& units = ctx.runtime.units;
    const int n = frame.n_atoms();
    const int block = cuda::kIndependentBlock;
    const int grid = cuda::grid_size(n, block);
    if (ctx.at(ATV::md::Phase::initial_integrate))
    {
        const double decay = std::exp(-dt_ / damp_);
        // (k_B T (1 - decay^2) / mvv2e)^(1/2); the kernel divides by sqrt(m).
        const double noise = std::sqrt(-std::expm1(-2 * dt_ / damp_) * units.boltzmann_constant() * temperature_ /
                                       units.kinetic_energy.scale());
        drift_and_thermalize<<<grid, block, 0, stream>>>(
            a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr, a.vx, a.vy, a.vz, a.mass, a.image, frame.force_fault, a.tag,
            ctx.runtime.device_step, static_cast<long long>(ctx.step), ctx.runtime.host_box,
            static_cast<mixed_t>(0.5 * dt_), static_cast<mixed_t>(decay), static_cast<mixed_t>(noise), seed_,
            prepared_ ? prepared_->normals.data().get() : nullptr, prepared_ ? prepared_->stamp.data().get() : nullptr,
            n);
    }
    else
    {
        kick<<<grid, block, 0, stream>>>(a.vx, a.vy, a.vz, a.fx, a.fy, a.fz, a.mass, frame.force_fault, a.tag,
                                         ctx.runtime.device_step, static_cast<long long>(ctx.step),
                                         static_cast<mixed_t>(dt_ * units.velocity_impulse.scale()), n);
    }
}

} // namespace ATV::cuda::md
