#include "atomiverse/core/dynamics_math.h"
/// @file cuda/dynamics/fix_langevin.cu
/// @brief CUDA Langevin thermostat kernel.

#include "atomiverse/core/respa.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/dynamics/fix_langevin.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/curand_kernel.h>
#include <cmath>
#include <cstdint>

namespace ATV {

namespace cuda {
namespace md {

namespace {

// Drag and noise are computed in integration precision and added to the
// fixed-point force like every other classical contribution.
__global__ void
apply_langevin(const mixed_t* __restrict__ vx, const mixed_t* __restrict__ vy,
               const mixed_t* __restrict__ vz, fixed_t* __restrict__ fx,
               fixed_t* __restrict__ fy, fixed_t* __restrict__ fz,
               const mixed_t* __restrict__ mass,
               const std::int64_t* __restrict__ tag, ForceFault* fault,
               std::uint64_t seed, const long long* step_ptr, long long step,
               bool setup, bool respa, double T_start, double T_stop,
               BigInt nfirst, BigInt nlast, mixed_t damp, mixed_t dt,
               mixed_t ftm2v, mixed_t boltz, mixed_t mvv2e, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    // The live setpoint follows the device step (matches CPU
    // compute_target), so a replayed graph ramps like the eager launch.
    const long long now = current_step(step_ptr, step);
    const mixed_t T_live = static_cast<mixed_t>(ATV::md::ramp_target(
        T_start, T_stop, BigInt(now) + (respa && !setup && now < nlast), nfirst,
        nlast));
    // Match CPU re-preparation at a completed step. Unsigned subtraction
    // gives initial setup its own draw before production counter zero.
    const std::uint64_t counter =
        static_cast<std::uint64_t>(now) - static_cast<std::uint64_t>(setup);
    const mixed_t m = mass[i];
    // gfactor1 (drag): `-m / (damp · ftm2v)`. Force = gfactor1 · v.
    const mixed_t gfactor1 = -m / (damp * ftm2v);
    // gfactor2 (random): `sqrt(2 m kB T_live / (damp · dt · mvv2e)) / ftm2v`.
    const mixed_t gfactor2_inside =
        mixed_t(2) * m * boltz * T_live / (damp * dt * mvv2e);
    const mixed_t gfactor2 = sqrt(gfactor2_inside) / ftm2v;

    // Two normal2_double calls consume eight 32-bit outputs per step.
    // Global tags select subsequences, so sorting/migration needs no RNG state.
    curandStatePhilox4_32_10_t state;
    // Keep a distinct 2^62-output window from initialization and Brownian.
    curand_init(seed, static_cast<unsigned long long>(tag[i]),
                (2ull << 62) + 8ull * counter, &state);
    const double2 xy = curand_normal2_double(&state);
    const double2 zw = curand_normal2_double(&state);

    add_force_owned(fx, i, gfactor1 * vx[i] + gfactor2 * mixed_t(xy.x), fault);
    add_force_owned(fy, i, gfactor1 * vy[i] + gfactor2 * mixed_t(xy.y), fault);
    add_force_owned(fz, i, gfactor1 * vz[i] + gfactor2 * mixed_t(zw.x), fault);
}

} // anonymous namespace

void FixLangevin::before_launch(const LaunchContext& ctx) {
    // Host mirror of the device setpoint for T_target(); no device work.
    // Respa::run increments ntimestep before recurse. Keep the random
    // stream on the original step and avoid advancing past the ramp end.
    const bool advance =
        ctx.runtime.md.respa && !ctx.initializing_forces && ctx.step < nlast_;
    T_live_ = ATV::md::ramp_target(T_start_, T_stop_, ctx.step + advance,
                                   nfirst_, nlast_);
}

void FixLangevin::launch(const LaunchContext& ctx) {
    // Explicit on(phase) registration can bypass the thermostat binding.
    const auto& md = ctx.runtime.md;
    if (md.respa
        && (!ctx.at(ATV::md::Phase::post_force)
            || md.respa_level != md.respa->outermost()))
        throw std::invalid_argument(
            "fix_langevin requires outermost post_force under run_style respa");

    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    int n = frame.n_atoms();
    int block = cuda::kDefaultBlock;
    int grid = cuda::grid_size(n);
    // The setup force pass runs eagerly before the device step is synced:
    // it keys on the host step.
    const long long* step_ptr =
        ctx.initializing_forces ? nullptr : ctx.runtime.device_step;
    apply_langevin<<<grid, block, 0, stream>>>(
        frame.atoms.vx, frame.atoms.vy, frame.atoms.vz, frame.atoms.fx,
        frame.atoms.fy, frame.atoms.fz, frame.atoms.mass, frame.atoms.tag,
        frame.force_fault, seed_, step_ptr, static_cast<long long>(ctx.step),
        ctx.initializing_forces, ctx.runtime.md.respa != nullptr, T_start_,
        T_stop_, nfirst_, nlast_, static_cast<mixed_t>(damp_),
        static_cast<mixed_t>(dt_),
        static_cast<mixed_t>(ctx.runtime.units.velocity_impulse.scale()),
        static_cast<mixed_t>(ctx.runtime.units.boltzmann_constant()),
        static_cast<mixed_t>(ctx.runtime.units.kinetic_energy.scale()), n);
}

} // namespace md
} // namespace cuda
} // namespace ATV
