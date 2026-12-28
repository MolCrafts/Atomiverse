/// @file cuda/dynamics/nose_hoover_nh.cu
/// @brief Device-resident Nosé–Hoover integrator: NPT, NPH without the atom
///        thermostat, or NVT. Scalar NHC laws are shared with CPU.
#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/internal/masses.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/dynamics/distance_constraints.cuh"
#include "atomiverse/cuda/dynamics/nose_hoover_nh.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ATV::cuda::md
{
namespace
{
struct NptParameters
{
    double temperature, stop_temperature, tau_t, tau_p, pressure, dt, drag;
    int atom_chain, barostat_chain, pressure_dimensions;
    BigInt first, last, dof, atoms;
    bool coupled[3];
    // A faulted run keeps every chain, cell and atom at the faulting step.
    const ForceFault* fault;
    // The run's unit factors.
    double boltz, mvv2e, ftm2v;
    // False is NPH (`temperature` is then t0).
    bool thermostat;
};

struct NptHistory
{
    double *qt, *qb, *eta_t, *eta_b, *dot_t, *dot_b, *dotdot_t, *dotdot_b;
    double kt, mass, kinetic, reference_volume;
    double eps[3], scale[3];
    internal::NhDrift drift;
    bool anisotropic;
};

__global__ void initialize_history(NptHistory* history, NptParameters p, const geom_t* cell)
{
    auto& h = *history;
    h.reference_volume = cell[0] * cell[4] * cell[8];
    h.kt = p.boltz * p.temperature;
    // NVT (tau_P = 0) has no barostat mass.
    h.mass = p.tau_p > 0 ? ((static_cast<double>(p.atoms) + 1.0) * h.kt) / ((1.0 / p.tau_p) * (1.0 / p.tau_p)) : 0.0;
    if (p.thermostat)
    {
        for (int k = 0; k < p.atom_chain; ++k)
            h.qt[k] = (k == 0 ? static_cast<double>(p.dof) : 1.0) * h.kt * p.tau_t * p.tau_t;
        for (int k = 1; k < p.atom_chain; ++k)
            h.dotdot_t[k] = -h.kt / h.qt[k];
    }
    for (int k = 0; k < p.barostat_chain; ++k)
        h.qb[k] = h.kt * p.tau_p * p.tau_p;
    for (int k = 1; k < p.barostat_chain; ++k)
        h.dotdot_b[k] = -h.kt / h.qb[k];
}

/// Number of independent strain rates, which the barostat chain thermostats:
/// one when all three edges move together.
__device__ int strain_dof(const NptParameters& p) { return p.pressure_dimensions == 3 ? 1 : p.pressure_dimensions; }

__device__ void barostat_chain(NptHistory& h, const NptParameters& p)
{
    if (!p.barostat_chain)
        return;
    double ke = 0;
    for (int a = 0; a < 3; ++a)
    {
        if (p.coupled[a])
            ke += h.mass * h.eps[a] * h.eps[a];
    }
    ke *= 0.5;
    const double scale = ATV::md::nhc_half_step(h.eta_b, h.dot_b, h.qb, p.barostat_chain, ke, strain_dof(p) * h.kt,
                                                h.kt, 0.5 * p.dt, 1.0 - p.drag * p.dt / p.tau_p, h.dotdot_b);
    for (int a = 0; a < 3; ++a)
    {
        if (p.coupled[a])
            h.eps[a] *= scale;
    }
}

// ── Scalar stages (one thread; each early-returns on a frozen run) ────────

__device__ void atom_chain(NptHistory& h, const NptParameters& p, long long step, bool initial)
{
    if (initial)
        barostat_chain(h, p);
    if (!p.thermostat)
        return;
    if (initial)
    {
        h.kt = p.boltz * ATV::md::ramp_target(p.temperature, p.stop_temperature, step < p.last ? step + 1 : step,
                                              p.first, p.last);
        for (int k = 0; k < p.atom_chain; ++k)
            h.qt[k] = (k == 0 ? static_cast<double>(p.dof) : 1.0) * h.kt * p.tau_t * p.tau_t;
    }
    const double scale =
        ATV::md::nhc_half_step(h.eta_t, h.dot_t, h.qt, p.atom_chain, h.kinetic, static_cast<double>(p.dof) * h.kt, h.kt,
                               0.5 * p.dt, 1.0 - p.drag * p.dt / p.tau_t, h.dotdot_t);
    h.scale[0] = h.scale[1] = h.scale[2] = scale;
}

__device__ void barostat_scale(NptHistory& h, const NptParameters& p)
{
    double sum = 0;
    for (int a = 0; a < 3; ++a)
    {
        if (p.coupled[a])
            sum += h.eps[a];
    }
    const BigInt atoms = p.atoms;
    const double mtk = p.pressure_dimensions > 0
                           ? sum / (static_cast<double>(p.pressure_dimensions) * static_cast<double>(atoms))
                           : 0.0;
    for (int a = 0; a < 3; ++a)
        h.scale[a] = exp(-(h.eps[a] + mtk) * 0.25 * p.dt);
    h.anisotropic = h.scale[0] != h.scale[1] || h.scale[1] != h.scale[2];
    if (!h.anisotropic)
        h.kinetic *= (h.scale[0] * h.scale[0]) * (h.scale[0] * h.scale[0]);
}

__device__ void pressure_update(NptHistory& h, const NptParameters& p, const double* ke, const SystemScalars* scalars,
                                const geom_t* cell)
{
    const double volume = cell[0] * cell[4] * cell[8];
    if (!(volume > 0))
        return;
    double axes[3];
    double diagonal[3];
    double active_ke = 0;
    for (int a = 0; a < 3; ++a)
    {
        axes[a] = 0.5 * p.mvv2e * ke[1 + a];
        diagonal[a] = scalars->stress[a] + 2.0 * axes[a];
        if (p.coupled[a])
            active_ke += axes[a];
    }
    if (h.anisotropic)
    {
        h.kinetic = 0.5 * p.mvv2e * ke[0];
        h.anisotropic = false;
    }
    if (p.pressure_dimensions == 3)
    {
        const double average = (diagonal[0] + diagonal[1] + diagonal[2]) / 3.0;
        diagonal[0] = diagonal[1] = diagonal[2] = average;
    }
    const BigInt atoms = p.atoms;
    const double mtk = p.pressure_dimensions > 0
                           ? 2.0 * active_ke / (static_cast<double>(p.pressure_dimensions) * static_cast<double>(atoms))
                           : 0.0;
    for (int a = 0; a < 3; ++a)
    {
        if (p.coupled[a])
        {
            h.eps[a] += (volume * (diagonal[a] / volume - p.pressure) + mtk) / h.mass * (0.5 * p.dt);
            h.eps[a] *= 1.0 - p.drag * p.dt / p.tau_p;
        }
    }
}

/// The next cell (P6) from the current strain rate. The cell itself is
/// committed by the position propagation, which reads only `next_box`.
__device__ void next_cell(NptHistory& h, const geom_t* cell, Box seed, double dt)
{
    geom_t next[9];
    for (int k = 0; k < 9; ++k)
        next[k] = cell[k];
    for (int a = 0; a < 3; ++a)
    {
        const double half = exp(0.5 * dt * h.eps[a]);
        h.drift.step[a] = dt * half;
        h.drift.strain[a] = expm1(dt * h.eps[a]);
        next[4 * a] = std::fma(cell[4 * a], h.drift.strain[a], cell[4 * a]);
    }
    seed.resident = nullptr;
    seed.assign_cell(next);
    h.drift.next_box = seed;
}

__device__ void publish_energy(NptHistory& h, const NptParameters& p, SystemScalars* scalars, const geom_t* cell)
{
    double energy = h.kinetic + scalars->energy;
    for (int a = 0; a < 3; ++a)
    {
        if (p.coupled[a])
            energy += 0.5 * h.mass * h.eps[a] * h.eps[a];
    }
    if (p.thermostat)
    {
        for (int k = 0; k < p.atom_chain; ++k)
            energy += 0.5 * h.qt[k] * h.dot_t[k] * h.dot_t[k];
        energy += static_cast<double>(p.dof) * h.kt * h.eta_t[0];
        for (int k = 1; k < p.atom_chain; ++k)
            energy += h.kt * h.eta_t[k];
    }
    for (int k = 0; k < p.barostat_chain; ++k)
        energy += 0.5 * h.qb[k] * h.dot_b[k] * h.dot_b[k];
    if (p.barostat_chain)
        energy += strain_dof(p) * h.kt * h.eta_b[0];
    for (int k = 1; k < p.barostat_chain; ++k)
        energy += h.kt * h.eta_b[k];
    if (p.pressure_dimensions)
        energy += p.pressure * (cell[0] * cell[4] * cell[8] - h.reference_volume);
    scalars->kinetic = h.kinetic;
    scalars->conserved = energy;
}

__device__ void clear_kinetic(double* ke) { ke[0] = ke[1] = ke[2] = ke[3] = 0.0; }

// ── Fused launches: one single-thread kernel between grid passes ──────────

/// initial_integrate P1-P2: barostat and atom chains at the ramped target.
__global__ void initial_chains(NptHistory* history, NptParameters p, double* ke, const long long* step_ptr,
                               long long step)
{
    if (state_frozen(p.fault))
        return;
    if (p.thermostat)
    {
        history->kinetic = 0.5 * p.mvv2e * ke[0];
        clear_kinetic(ke);
    }
    atom_chain(*history, p, current_step(step_ptr, step), true);
}

/// initial_integrate P3-P4: strain rate from the scaled kinetic tensor and
/// the barostat velocity scale.
__global__ void initial_barostat(NptHistory* history, NptParameters p, double* ke, const SystemScalars* scalars,
                                 const geom_t* cell)
{
    if (state_frozen(p.fault))
        return;
    auto& h = *history;
    pressure_update(h, p, ke, scalars, cell);
    barostat_scale(h, p);
    clear_kinetic(ke);
}

/// The P6 cell of one drift over `dt`: the run step, or the innermost rRESPA
/// step (with dt/2, before and after the position update).
__global__ void drift_cell(NptHistory* history, NptParameters p, const geom_t* cell, Box seed, double dt)
{
    if (state_frozen(p.fault))
        return;
    next_cell(*history, cell, seed, dt);
}

/// end_of_step P8: measured kinetic energy, then the barostat scale.
__global__ void final_barostat(NptHistory* history, NptParameters p, double* ke, SystemScalars* scalars)
{
    if (state_frozen(p.fault))
        return;
    auto& h = *history;
    h.kinetic = 0.5 * p.mvv2e * ke[0];
    barostat_scale(h, p);
    ATV::md::rescale_kinetic_stress(scalars->stress_kinetic, h.scale[0] * h.scale[0], h.scale[1] * h.scale[1],
                                    h.scale[2] * h.scale[2]);
    clear_kinetic(ke);
}

/// end_of_step P9-P11: strain rate, atom chain, barostat chain and the
/// conserved quantity (none of them reads the velocities P10 rescales).
__global__ void final_chains(NptHistory* history, NptParameters p, double* ke, SystemScalars* scalars,
                             const geom_t* cell, const long long* step_ptr, long long step)
{
    if (state_frozen(p.fault))
        return;
    auto& h = *history;
    pressure_update(h, p, ke, scalars, cell);
    if (p.thermostat)
    {
        atom_chain(h, p, current_step(step_ptr, step), false);
        ATV::md::rescale_kinetic_stress(scalars->stress_kinetic, h.scale[0], h.scale[1], h.scale[2]);
    }
    barostat_chain(h, p);
    publish_energy(h, p, scalars, cell);
    clear_kinetic(ke);
}

/// Per-axis kinetic tensor of the block's rows into `buf` (total, x, y, z).
__device__ void accumulate_kinetic(double mx, double my, double mz, acc_t* __restrict__ buf)
{
    // One CUB collective preserves the three independent kinetic components.
    ::cuda::std::array<double, 3> my_vals = {mx, my, mz};
    using Reduce = cub::BlockReduce<::cuda::std::array<double, 3>, kDefaultBlock>;
    __shared__ Reduce::TempStorage reduction;
    const auto out = Reduce(reduction).Reduce(my_vals, SumComponents<double, 3>{});
    if (threadIdx.x == 0)
    {
        double bx = out[0];
        double by = out[1];
        double bz = out[2];
        atomicAdd(&buf[1], bx);
        atomicAdd(&buf[2], by);
        atomicAdd(&buf[3], bz);
        atomicAdd(&buf[0], bx + by + bz);
    }
}

/// Optionally rescale the velocities by the history's scale, then reduce
/// the kinetic tensor of the result.
template <bool Scale, bool Reduce, bool Barostat = false>
__global__ __launch_bounds__(ATV::cuda::kDefaultBlock,
                             4) void scale_reduce(mixed_t* __restrict__ vx, mixed_t* __restrict__ vy,
                                                  mixed_t* __restrict__ vz, const mixed_t* __restrict__ mass,
                                                  const NptHistory* history, acc_t* __restrict__ buf, int n,
                                                  const ForceFault* fault)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double mx = 0.0;
    double my = 0.0;
    double mz = 0.0;
    if (i < n)
    {
        mixed_t ux = vx[i];
        mixed_t uy = vy[i];
        mixed_t uz = vz[i];
        if (Scale && !state_frozen(fault))
        {
            ux *= static_cast<mixed_t>(history->scale[0]);
            uy *= static_cast<mixed_t>(history->scale[1]);
            uz *= static_cast<mixed_t>(history->scale[2]);
            if constexpr (Barostat)
            {
                ux *= static_cast<mixed_t>(history->scale[0]);
                uy *= static_cast<mixed_t>(history->scale[1]);
                uz *= static_cast<mixed_t>(history->scale[2]);
            }
            vx[i] = ux;
            vy[i] = uy;
            vz[i] = uz;
        }
        if (Reduce)
        {
            const auto m = static_cast<double>(mass[i]);
            const double a = ux;
            const double b = uy;
            const double c = uz;
            mx = m * a * a;
            my = m * b * b;
            mz = m * c * c;
        }
    }
    if (Reduce)
        accumulate_kinetic(mx, my, mz, buf);
}

/// P4 velocity scale fused with the P5 / P7 half kick.
template <bool Scale>
__global__ void scale_kick(mixed_t* vx, mixed_t* vy, mixed_t* vz, const fixed_t* fx, const fixed_t* fy,
                           const fixed_t* fz, const mixed_t* mass, const NptHistory* history, ForceFault* fault,
                           const std::int64_t* tag, const long long* step_ptr, long long step, mixed_t half_dt,
                           mixed_t ftm2v, int n)
{
    if (!forces_consumable(fault, tag, step_ptr, step))
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        mixed_t ux = vx[i];
        mixed_t uy = vy[i];
        mixed_t uz = vz[i];
        if (Scale)
        {
            ux *= static_cast<mixed_t>(history->scale[0]);
            uy *= static_cast<mixed_t>(history->scale[1]);
            uz *= static_cast<mixed_t>(history->scale[2]);
            ux *= static_cast<mixed_t>(history->scale[0]);
            uy *= static_cast<mixed_t>(history->scale[1]);
            uz *= static_cast<mixed_t>(history->scale[2]);
        }
        const mixed_t factor = half_dt * ftm2v / mass[i];
        vx[i] = std::fma(factor, decode_force<mixed_t>(fx[i]), ux);
        vy[i] = std::fma(factor, decode_force<mixed_t>(fy[i]), uy);
        vz[i] = std::fma(factor, decode_force<mixed_t>(fz[i]), uz);
    }
}

__global__ void seed_kinetic(NptHistory* history, NptParameters p, SystemScalars* scalars, const geom_t* cell)
{
    history->kinetic = scalars->kinetic;
    publish_energy(*history, p, scalars, cell);
}

// Coordinates are reconstructed, propagated and wrapped in integration
// precision against the FP64 next cell, then split again. The first thread
// commits the next cell (no thread reads the old one here).
__global__ void propagate_positions(pos_t* x, pos_t* y, pos_t* z, pos_t* xc, pos_t* yc, pos_t* zc, const mixed_t* vx,
                                    const mixed_t* vy, const mixed_t* vz, ImageInt* image,
                                    const internal::NhDrift* drift, geom_t* cell, int n, const ForceFault* fault)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (state_frozen(fault))
        return;
    if (i == 0)
    {
        for (int a = 0; a < 3; ++a)
            cell[4 * a] = drift->next_box.cell[4 * a];
    }
    if (i >= n)
        return;
    using ATV::md::internal::nh_drift;
    mixed_t value[3] = {nh_drift(load_position(x, xc, i), vx[i], static_cast<mixed_t>(drift->strain[0]),
                                 static_cast<mixed_t>(drift->step[0])),
                        nh_drift(load_position(y, yc, i), vy[i], static_cast<mixed_t>(drift->strain[1]),
                                 static_cast<mixed_t>(drift->step[1])),
                        nh_drift(load_position(z, zc, i), vz[i], static_cast<mixed_t>(drift->strain[2]),
                                 static_cast<mixed_t>(drift->step[2]))};
    for (int a = 0; a < 3; ++a)
    {
        const mixed_t shift = floor(value[a] * static_cast<mixed_t>(drift->next_box.inv_l[a]));
        value[a] -= static_cast<mixed_t>(drift->next_box.cell[4 * a]) * shift;
        // The wrapped lattice translation joins the image flags, keeping x +
        // L·image continuous.
        if (image != nullptr)
            image[3 * i + a] = static_cast<ImageInt>(image[3 * i + a] + static_cast<int>(shift));
    }
    store_position(x, xc, i, value[0]);
    store_position(y, yc, i, value[1]);
    store_position(z, zc, i, value[2]);
}
} // namespace

struct NoseHooverNH::State
{
    thrust::device_vector<double> chain;
    thrust::device_vector<double> ke;
    thrust::device_vector<NptHistory> history;
    State() : ke(4), history(1) {}
    NptParameters parameters{};
};

NoseHooverNH::NoseHooverNH(double temperature, double tau_t, double pressure, double tau_p, double dt, double drag,
                           int atom_chain, int barostat_chain, std::array<bool, 3> coupled,
                           std::optional<double> stop_temperature)
    : T_target_(temperature), T_stop_(stop_temperature.value_or(temperature)), tau_T_(tau_t), P_target_(pressure),
      tau_P_(tau_p), dt_(dt), drag_(drag), thermostat_(tau_t > 0), barostat_(tau_p > 0), mtchain_(atom_chain),
      mpchain_(barostat_chain), couple_axis_(coupled), T_live_(temperature)
{
    if (!(tau_t >= 0))
    {
        throw std::invalid_argument("NoseHooverNH: tau_T must be positive (fix npt, fix nvt) or 0 "
                                    "(fix nph)");
    }
    if (!(tau_p >= 0))
    {
        throw std::invalid_argument("NoseHooverNH: tau_P must be positive (fix npt, fix nph) or 0 "
                                    "(fix nvt)");
    }
    if (!thermostat_ && !barostat_)
        throw std::invalid_argument("NoseHooverNH: tau_T = tau_P = 0 is fix nve; use VelocityVerlet");
    // NVT (tau_P = 0) has no barostat axis and no barostat chain.
    if (!barostat_)
    {
        couple_axis_ = {false, false, false};
        mpchain_ = 0;
    }
    if (stop_temperature && (!(*stop_temperature >= 0.0) || !std::isfinite(*stop_temperature)))
        throw std::invalid_argument("NoseHooverNH: T_stop must be finite and >= 0");
    if (!thermostat_ && stop_temperature)
    {
        throw std::invalid_argument("NoseHooverNH: a temperature ramp (T_stop) needs a thermostat "
                                    "(tau_T > 0)");
    }
    if ((thermostat_ && !(temperature > 0)) || !(dt >= 0) || atom_chain < 1 || barostat_chain < 0)
    {
        throw std::invalid_argument("NoseHooverNH requires positive "
                                    "T/tau/chain lengths and nonnegative dt");
    }
    pdim_ = static_cast<int>(couple_axis_[0]) + static_cast<int>(couple_axis_[1]) + static_cast<int>(couple_axis_[2]);
}
NoseHooverNH::~NoseHooverNH() = default;
NoseHooverNH::NoseHooverNH(NoseHooverNH&&) noexcept = default;
NoseHooverNH& NoseHooverNH::operator=(NoseHooverNH&&) noexcept = default;

void NoseHooverNH::check_frame(const cpu::Frame& frame, int /*massless_sites*/) const
{
    cpu::md::internal::require_masses(frame, 0, "NoseHooverNH");
}

void NoseHooverNH::build(const BuildContext& ctx)
{
    if (!ctx.runtime.host_box.ortho)
    {
        throw std::runtime_error("cuda::md::NoseHooverNH: triclinic cells are not supported — "
                                 "the CUDA MTK barostat scales the three diagonal cell edges only. "
                                 "Use an orthorhombic cell (zero tilts), or run the triclinic NPT "
                                 "on the CPU backend (NoseHooverNH / ParrinelloRahmanNPT)");
    }
    state_ = std::make_unique<State>();
    auto& s = *state_;
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const auto& a = ctx.frame.atoms;
    // Without a thermostat the masses use t0, set once from the given reference
    // or the current temperature (one readback, outside the loop).
    if (!thermostat_ && t0_ == 0)
    {
        t0_ = T_target_;
        if (!(t0_ > 0))
        {
            const int n = ctx.frame.n_atoms();
            double* ke = thrust::raw_pointer_cast(s.ke.data());
            scale_reduce<false, true><<<std::max(1, grid_size(n)), kDefaultBlock, 0, stream>>>(
                a.vx, a.vy, a.vz, a.mass, thrust::raw_pointer_cast(s.history.data()), ke, n, ctx.frame.force_fault);
            ATV_CUDA_CHECK(cudaGetLastError());
            double mv2 = 0;
            ATV_CUDA_CHECK(cudaMemcpyAsync(&mv2, ke, sizeof(double), cudaMemcpyDeviceToHost, stream));
            ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
            ATV_CUDA_CHECK(cudaMemsetAsync(ke, 0, s.ke.size() * sizeof(double), stream));
            t0_ = ctx.runtime.units.kinetic_energy.scale() * mv2 /
                  (static_cast<double>(ctx.runtime.md.n_dof_global) * ctx.runtime.units.boltzmann_constant());
            if (!(t0_ >= 1e-6))
            {
                t0_ = 0;
                throw std::runtime_error("cuda::md::NoseHooverNH: current temperature too close "
                                         "to zero; give T_target as the barostat reference "
                                         "temperature");
            }
        }
    }
    s.parameters = {thermostat_ ? T_target_ : t0_,
                    T_stop_,
                    tau_T_,
                    tau_P_,
                    // Target pressure as energy/volume.
                    P_target_ / ctx.runtime.units.pressure.scale(),
                    dt_,
                    drag_,
                    mtchain_,
                    mpchain_,
                    pdim_,
                    nfirst_,
                    nlast_,
                    ctx.runtime.md.n_dof_global,
                    ctx.frame.n_atoms(),
                    {couple_axis_[0], couple_axis_[1], couple_axis_[2]},
                    nullptr,
                    ctx.runtime.units.boltzmann_constant(),
                    ctx.runtime.units.kinetic_energy.scale(),
                    ctx.runtime.units.velocity_impulse.scale(),
                    thermostat_};
    s.chain.resize(4 * (mtchain_ + mpchain_));
    NptHistory h{};
    h.qt = thrust::raw_pointer_cast(s.chain.data());
    h.eta_t = h.qt + mtchain_;
    h.dot_t = h.eta_t + mtchain_;
    h.dotdot_t = h.dot_t + mtchain_;
    h.qb = h.dotdot_t + mtchain_;
    h.eta_b = h.qb + mpchain_;
    h.dot_b = h.eta_b + mpchain_;
    h.dotdot_b = h.dot_b + mpchain_;
    ATV_CUDA_CHECK(
        cudaMemsetAsync(thrust::raw_pointer_cast(s.chain.data()), 0, s.chain.size() * sizeof(double), stream));
    ATV_CUDA_CHECK(cudaMemcpy(thrust::raw_pointer_cast(s.history.data()), &h, sizeof(h), cudaMemcpyHostToDevice));
    initialize_history<<<1, 1, 0, stream>>>(thrust::raw_pointer_cast(s.history.data()), s.parameters, ctx.frame.box);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void NoseHooverNH::initialize_forces(const LaunchContext& ctx)
{
    if (ctx.at(ATV::md::Phase::end_of_step))
    {
        seed_kinetic<<<1, 1, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            thrust::raw_pointer_cast(state_->history.data()), state_->parameters, ctx.frame.scalars, ctx.frame.box);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void NoseHooverNH::before_launch(const LaunchContext& ctx)
{
    // Host mirror of the device ramp for T_target(); no device work.
    if (thermostat_ && ctx.at(ATV::md::Phase::initial_integrate))
    {
        T_live_ =
            ATV::md::ramp_target(T_target_, T_stop_, ctx.step < nlast_ ? ctx.step + 1 : ctx.step, nfirst_, nlast_);
    }
}

// The ramp reads the device step during graph replay.
void NoseHooverNH::launch(const LaunchContext& ctx)
{
    auto& s = *state_;
    auto& f = ctx.frame;
    auto* const stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const int n = f.n_atoms();
    const int blocks = std::max(1, grid_size(n));
    auto p = s.parameters;
    p.first = nfirst_;
    p.last = nlast_;
    p.fault = f.force_fault;
    NptHistory* history = thrust::raw_pointer_cast(s.history.data());
    double* ke = thrust::raw_pointer_cast(s.ke.data());
    const long long* step_ptr = ctx.runtime.device_step;
    const auto step = static_cast<long long>(ctx.step);
    const auto& a = f.atoms;
    // Under rRESPA: chains and barostat on the outermost level, a kick with the
    // level's own step on every level, remap and drift on the innermost level.
    // Under Verlet the one level is both.
    const int level = ctx.runtime.md.respa_level;
    const auto* respa = level >= 0 ? ctx.runtime.md.respa : nullptr;
    const bool outermost = (respa == nullptr) || level == respa->outermost();
    const bool innermost = (respa == nullptr) || level == 0;
    const double level_dt = respa ? respa->step(level, dt_) : dt_;
    if (ctx.at(ATV::md::Phase::initial_integrate))
    {
        if (outermost)
        {
            // SHAKE may have changed velocities since the final chain half.
            // Measure before P2, then reuse the buffer for the P3 tensor.
            if (thermostat_)
            {
                scale_reduce<false, true>
                    <<<blocks, kDefaultBlock, 0, stream>>>(a.vx, a.vy, a.vz, a.mass, history, ke, n, f.force_fault);
            }
            initial_chains<<<1, 1, 0, stream>>>(history, p, ke, step_ptr,
                                                step); // P1-2
            if (!barostat_)
            {
                // NVT: P2 scales the velocities; no pressure, so no pressure
                // tensor reduction and no P3-4.
                scale_reduce<true, false>
                    <<<blocks, kDefaultBlock, 0, stream>>>(a.vx, a.vy, a.vz, a.mass, history, ke, n, f.force_fault);
                scale_kick<false><<<blocks, kDefaultBlock, 0, stream>>>(
                    a.vx, a.vy, a.vz, a.fx, a.fy, a.fz, a.mass, history, f.force_fault, a.tag, step_ptr, step,
                    static_cast<mixed_t>(0.5 * level_dt), static_cast<mixed_t>(p.ftm2v), n); // P5
            }
            else
            {
                // NPH: no atom chain, so P2 leaves the velocities unscaled.
                if (thermostat_)
                {
                    scale_reduce<true, true>
                        <<<blocks, kDefaultBlock, 0, stream>>>(a.vx, a.vy, a.vz, a.mass, history, ke, n, f.force_fault);
                }
                else
                {
                    scale_reduce<false, true>
                        <<<blocks, kDefaultBlock, 0, stream>>>(a.vx, a.vy, a.vz, a.mass, history, ke, n, f.force_fault);
                }
                initial_barostat<<<1, 1, 0, stream>>>(history, p, ke, f.scalars,
                                                      f.box); // P3-4
                scale_kick<true><<<blocks, kDefaultBlock, 0, stream>>>(
                    a.vx, a.vy, a.vz, a.fx, a.fy, a.fz, a.mass, history, f.force_fault, a.tag, step_ptr, step,
                    static_cast<mixed_t>(0.5 * level_dt), static_cast<mixed_t>(p.ftm2v), n); // P4-5
            }
        }
        else
        {
            scale_kick<false><<<blocks, kDefaultBlock, 0, stream>>>(
                a.vx, a.vy, a.vz, a.fx, a.fy, a.fz, a.mass, history, f.force_fault, a.tag, step_ptr, step,
                static_cast<mixed_t>(0.5 * level_dt), static_cast<mixed_t>(p.ftm2v), n);
        }
        if (innermost)
        {
            drift_cell<<<1, 1, 0, stream>>>(history, p, f.box, ctx.runtime.host_box,
                                            level_dt); // P6 cell
            DistanceConstraints::ShakeChain::apply(ctx.runtime.md.shake, ctx, &history->drift);
            propagate_positions<<<blocks, kDefaultBlock, 0, stream>>>(a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr, a.vx,
                                                                      a.vy, a.vz, a.image, &history->drift, f.box, n,
                                                                      f.force_fault); // P6
        }
    }
    else if (ctx.at(ATV::md::Phase::final_integrate))
    {
        scale_kick<false><<<blocks, kDefaultBlock, 0, stream>>>(
            a.vx, a.vy, a.vz, a.fx, a.fy, a.fz, a.mass, history, f.force_fault, a.tag, step_ptr, step,
            static_cast<mixed_t>(0.5 * level_dt), static_cast<mixed_t>(p.ftm2v),
            n); // P7
    }
    else if (ctx.at(ATV::md::Phase::end_of_step))
    {
        scale_reduce<false, true>
            <<<blocks, kDefaultBlock, 0, stream>>>(a.vx, a.vy, a.vz, a.mass, history, ke, n, f.force_fault);
        // NVT: P8 only publishes the kinetic energy (unit scale).
        final_barostat<<<1, 1, 0, stream>>>(history, p, ke, f.scalars); // P8
        if (barostat_)
        {
            scale_reduce<true, true, true>
                <<<blocks, kDefaultBlock, 0, stream>>>(a.vx, a.vy, a.vz, a.mass, history, ke, n, f.force_fault);
        }
        final_chains<<<1, 1, 0, stream>>>(history, p, ke, f.scalars, f.box, step_ptr, step); // P9-11
        if (thermostat_)
        {
            scale_reduce<true, false>
                <<<blocks, kDefaultBlock, 0, stream>>>(a.vx, a.vy, a.vz, a.mass, history, ke, n, f.force_fault); // P10
        }
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}

void NoseHooverNH::destroy(const DestroyContext& /*ctx*/) { state_.reset(); }
} // namespace ATV::cuda::md
