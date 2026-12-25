/// @file cuda/dynamics/fix_efield.cu
/// @brief CUDA constant and oscillating uniform electric field (LAMMPS `fix efield`).
///
/// Port of the constant-field charge term of LAMMPS `src/fix_efield.cpp`
/// (`FixEfield::post_force`: `f += q E qe2f`, `fsum[0] -= F · unwrap`), checkout
/// SHA e8c4c278a8. LAMMPS: Copyright (2003) Sandia Corporation, GNU GPL.

#include "atomiverse/cuda/dynamics/fix_efield.cuh"
#include "atomiverse/cuda/dynamics/fix_oscillating_efield.cuh"

#include <cmath>
#include <stdexcept>
#include <type_traits>

#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace ATV {
namespace cuda {
namespace md {
namespace {

struct Constant {};
struct Cosine {
    const long long* device_step;
    long long step;
    bool advanced;
    double dt, period, phase;
};

// One thread per owned atom. The force is an owned (non-atomic) fixed-point
// add; the energy is reduced in FP64 only when the step asks for it. The
// field (ex, ey, ez) arrives already scaled by the run's qe2f.
template <class Schedule>
__global__ void
efield_k(const pos_t* __restrict__ x, const pos_t* __restrict__ y,
         const pos_t* __restrict__ z, const pos_t* __restrict__ xc,
         const pos_t* __restrict__ yc, const pos_t* __restrict__ zc,
         const force_t* __restrict__ charge, const ImageInt* __restrict__ image,
         fixed_t* __restrict__ fx, fixed_t* __restrict__ fy,
         fixed_t* __restrict__ fz, ForceFault* fault,
         acc_t* __restrict__ energy, cuda::Box box_arg, double ex, double ey,
         double ez, bool forces, int n, Schedule schedule) {
    if constexpr (std::is_same_v<Schedule, Cosine>) {
        // LAMMPS FixEfield::update_efield_variables, specialized to one
        // equal-style cosine. All lanes participate, including a tail block.
        __shared__ double wave;
        if (threadIdx.x == 0) {
            const auto step = current_step(schedule.device_step, schedule.step)
                              + schedule.advanced;
            wave = cos(2.0 * M_PI * (step * schedule.dt) / schedule.period
                       + schedule.phase);
        }
        __syncthreads();
        ex *= wave;
        ey *= wave;
        ez *= wave;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    acc_t u = 0;
    if (i < n) {
        const double qi = static_cast<double>(charge[i]);
        const double fxi = qi * ex;
        const double fyi = qi * ey;
        const double fzi = qi * ez;
        if (forces) {
            add_force_owned(fx, i, fxi, fault);
            add_force_owned(fy, i, fyi, fault);
            add_force_owned(fz, i, fzi, fault);
        }
        if (energy != nullptr) {
            // LAMMPS Domain::unmap: r^u = r + H n (lattice vectors in the
            // columns of the row-major cell).
            const Box box = box_arg.current();
            const double r[3] = {static_cast<double>(load_position(x, xc, i)),
                                 static_cast<double>(load_position(y, yc, i)),
                                 static_cast<double>(load_position(z, zc, i))};
            double nimg[3] = {0, 0, 0};
            if (image != nullptr)
                for (int d = 0; d < 3; ++d)
                    nimg[d] = static_cast<double>(image[3 * i + d]);
            double ru[3];
            for (int a = 0; a < 3; ++a)
                ru[a] = r[a] + box.cell[3 * a] * nimg[0]
                        + box.cell[3 * a + 1] * nimg[1]
                        + box.cell[3 * a + 2] * nimg[2];
            u = -(fxi * ru[0] + fyi * ru[1] + fzi * ru[2]);
        }
    }
    // Null energy: no eflag this step (LAMMPS ev_set); the pointer is uniform.
    if (energy != nullptr) {
        using Reduce = cub::BlockReduce<acc_t, kDefaultBlock>;
        __shared__ typename Reduce::TempStorage reduction;
        const acc_t sum = Reduce(reduction).Sum(u);
        if (threadIdx.x == 0)
            atomicAdd(energy, sum);
    }
}

// One thread per owned atom: remove q E qe2f from a decoded force row (the
// caller passes the field already scaled by qe2f).
__global__ void efield_subtract_k(const force_t* __restrict__ charge,
                                  double* __restrict__ fx,
                                  double* __restrict__ fy,
                                  double* __restrict__ fz, double ex, double ey,
                                  double ez, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const double qi = static_cast<double>(charge[i]);
    fx[i] -= qi * ex;
    fy[i] -= qi * ey;
    fz[i] -= qi * ez;
}

std::uint64_t bits_of(double v) {
    std::uint64_t b = 0;
    std::memcpy(&b, &v, sizeof b);
    return b;
}

template <class Schedule>
void launch_field(const LaunchContext& ctx, double ex, double ey, double ez,
                  Schedule schedule) {
    auto& f = ctx.frame;
    const int n = f.n_local();
    if (n == 0)
        return;
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const auto& a = f.atoms;
    efield_k<Schedule><<<grid_size(n), kDefaultBlock, 0, stream>>>(
        a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr, a.charge, a.image, a.fx,
        a.fy, a.fz, f.force_fault,
        ctx.energy_requested ? &f.scalars->energy : nullptr,
        ctx.runtime.host_box, ex, ey, ez, ctx.forces_requested, n, schedule);
}

} // namespace

std::uint64_t FixEfield::graph_epoch() const {
    // Any field change re-captures: the components are kernel arguments.
    std::uint64_t h = bits_of(Ex);
    h = h * 0x9E3779B97F4A7C15ull ^ bits_of(Ey);
    h = h * 0x9E3779B97F4A7C15ull ^ bits_of(Ez);
    return h;
}

void FixEfield::launch(const LaunchContext& ctx) {
    launch_field(ctx, field_units_(Ex), field_units_(Ey), field_units_(Ez),
                 Constant{});
}

void FixOscillatingEfield::set_timestep(double timestep) {
    if (!std::isfinite(timestep) || timestep <= 0)
        throw std::invalid_argument(
            "FixOscillatingEfield: timestep must be finite and positive");
    dt = timestep;
}

std::uint64_t FixOscillatingEfield::graph_epoch() const {
    std::uint64_t h = bits_of(Ex0);
    for (double value : {Ey0, Ez0, period, dt, phase})
        h = h * 0x9E3779B97F4A7C15ull ^ bits_of(value);
    return h;
}

void FixOscillatingEfield::launch(const LaunchContext& ctx) {
    if (!std::isfinite(period) || period <= 0 || !std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument(
            "FixOscillatingEfield: period and dt must be finite and positive");
    if (!std::isfinite(Ex0) || !std::isfinite(Ey0) || !std::isfinite(Ez0)
        || !std::isfinite(phase))
        throw std::invalid_argument(
            "FixOscillatingEfield: amplitudes and phase must be finite");
    const bool advanced = !ctx.initializing_forces
                          && (ctx.at(ATV::md::Phase::force)
                              || ctx.at(ATV::md::Phase::post_force));
    launch_field(
        ctx, field_units_(Ex0), field_units_(Ey0), field_units_(Ez0),
        Cosine{ctx.initializing_forces ? nullptr : ctx.runtime.device_step,
               ctx.step, advanced, dt, period, phase});
}

void FixEfield::subtract_drive_force(const LaunchContext& ctx, int n,
                                     double* fx, double* fy, double* fz) const {
    if (n == 0)
        return;
    efield_subtract_k<<<grid_size(n), kDefaultBlock, 0,
                        static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
        ctx.frame.atoms.charge, fx, fy, fz, field_units_(Ex), field_units_(Ey),
        field_units_(Ez), n);
}

} // namespace md
} // namespace cuda
} // namespace ATV
