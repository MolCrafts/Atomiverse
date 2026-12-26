#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/minimize/cell_relax.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"

namespace ATV::cuda::minimizer {
namespace internal {
struct CellState {
    double scale[3], candidate[9], diagonal[3], pressure, residual;
    ConvergenceMetrics metrics;
    BigInt steps;
    double maximum, sum;
    bool guarded;
    bool invalid;

    __device__ bool frozen(const ForceFault* fault, const State* batch) const {
        return !batch->enabled || invalid || guarded || state_frozen(fault);
    }
};
} // namespace internal
namespace {
using internal::CellMode;
using internal::CellRule;
using internal::CellState;
using internal::State;
struct Parameters {
    double target, gain, limit, bulk, conversion, atom_step;
    bool stop_on_nan, anisotropic, active[3];
};
struct Norm {
    double maximum, sum;
};
struct Merge {
    __device__ Norm operator()(Norm a, Norm b) const {
        return {fmax(a.maximum, b.maximum), a.sum + b.sum};
    }
};
__device__ Norm reduce(Norm local) {
    using Reduction = cub::BlockReduce<Norm, kDefaultBlock>;
    __shared__ typename Reduction::TempStorage storage;
    return Reduction(storage).Reduce(local, Merge{});
}

// Validate the entire candidate before writing any coordinate. Recomputing
// the affine step costs one more streaming read but avoids a 3N snapshot.
enum class Pass { force, trial, commit };
template <Pass pass>
__global__ void atoms_k(Frame::Atoms a, int n, CellState* state, State* batch,
                        double atom_step, const ForceFault* fault) {
    if (state->frozen(fault, batch))
        return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Norm local{};
    if (i < n) {
        const fixed_t* forces[] = {a.fx, a.fy, a.fz};
        pos_t* pos[] = {a.x, a.y, a.z};
        pos_t* corr[] = {a.x_corr, a.y_corr, a.z_corr};
        const double max_force = state->metrics.max_force;
        const double inv = max_force > 1e-30 ? atom_step / max_force : 0;
        for (int d = 0; d < 3; ++d) {
            if constexpr (pass == Pass::force) {
                double force = decode_force<double>(forces[d][i]);
                local.sum += force * force;
            } else {
                double x = load_position(pos[d], corr[d], i);
                double s = state->scale[d];
                double dx = (s - 1) * x;
                if (atom_step != 0)
                    dx += s * inv * decode_force<double>(forces[d][i]);
                if constexpr (pass == Pass::commit) {
                    store_position(pos[d], corr[d], i, mixed_t(x + dx));
                } else {
                    local.maximum = fmax(local.maximum, fabs(dx));
                    local.sum += dx * dx;
                    if (!isfinite(pos_t(x + dx)))
                        local.sum = INFINITY;
                }
            }
        }
        if constexpr (pass == Pass::force)
            local.maximum = sqrt(local.sum);
    }
    if constexpr (pass != Pass::commit) {
        Norm total = reduce(local);
        if (!threadIdx.x) {
            atomic_max_nonneg(&state->maximum, total.maximum);
            atomicAdd(&state->sum, total.sum);
        }
    }
}

template <bool displacement>
__global__ void finish_norm(CellState* state, State* batch, int n,
                            const ForceFault* fault) {
    if (state->frozen(fault, batch))
        return;
    Norm total{state->maximum, state->sum};
    state->maximum = state->sum = 0;
    if (!isfinite(total.sum)) {
        state->invalid = true;
        batch->enabled = 0;
        return;
    }
    double rms = sqrt(total.sum / (3.0 * (n ? n : 1)));
    auto& m = state->metrics;
    if constexpr (displacement) {
        m.max_displacement = total.maximum;
        m.rms_displacement = rms;
        m.has_displacement = true;
    } else {
        m.max_force = total.maximum;
        m.rms_force = rms;
    }
}

__global__ void cell_vote(const CellState* state, CellRule rule,
                          const int* enabled, Verdict* vote) {
    if (!*enabled)
        return;
    double delta = 0;
    if (rule.axes[0] || rule.axes[1] || rule.axes[2]) {
        for (int d = 0; d < 3; ++d)
            if (rule.axes[d])
                delta = fmax(delta, fabs(state->diagonal[d] - rule.target));
    } else {
        delta = fabs(state->pressure - rule.target);
    }
    *vote = delta < rule.tolerance ? Verdict::Converged : Verdict::Continue;
}

__global__ void pressure_k(CellState* state, const SystemScalars* scalars,
                           Box box, Parameters p, State* batch, bool search,
                           const ForceFault* fault) {
    if (state->frozen(fault, batch))
        return;
    box = box.current();
    double volume = box.volume();
    const auto* w = scalars->stress;
    bool bad = !(volume > 0) || !isfinite(volume);
    for (int j = 0; j < 6; ++j)
        bad |= !isfinite(w[j]);
    double mean = (w[0] + w[1] + w[2]) / (3 * volume) * p.conversion;
    double residual = 0;
    for (int d = 0; d < 3; ++d) {
        double pressure = w[d] / volume * p.conversion;
        state->diagonal[d] = pressure;
        double delta =
            p.active[d] ? (p.anisotropic ? pressure : mean) - p.target : 0;
        residual = fmax(residual, fabs(delta));
        double ds = p.gain * delta / p.bulk;
        bad |= !isfinite(pressure) || !isfinite(delta) || !isfinite(ds);
        state->scale[d] = 1 + fmin(p.limit, fmax(-p.limit, ds));
    }
    const double reported =
        p.anisotropic
            ? (state->diagonal[0] + state->diagonal[1] + state->diagonal[2]) / 3
            : mean;
    bad |= !isfinite(reported) || !isfinite(mean);
    if (search) {
        for (int j = 0; j < 9; ++j) {
            box.cell[j] *= state->scale[j / 3];
            state->candidate[j] = box.cell[j];
            bad |= !isfinite(box.cell[j]);
        }
        double v = box.volume();
        bad |= !(v > 0) || !isfinite(v) || !isfinite(1 / v);
    }
    // Geometry and force errors stay fatal even with an energy guard.
    const bool nonfinite = !isfinite(scalars->energy);
    state->invalid = bad || (nonfinite && !p.stop_on_nan);
    if (state->invalid) {
        batch->enabled = 0;
        return;
    }
    if (nonfinite) {
        state->guarded = true;
        batch->metrics.energy = scalars->energy;
        state->metrics.energy = scalars->energy;
    }
    if (!search) {
        state->pressure = reported;
        state->residual = residual;
        auto& m = state->metrics;
        m.energy_change =
            state->steps ? fabs(m.energy - scalars->energy) : 1e30;
        m.energy = scalars->energy;
        ++state->steps;
        batch->metrics = m;
    }
}
__global__ void commit_cell(const CellState* state, geom_t* box,
                            const State* batch, const ForceFault* fault) {
    if (state->frozen(fault, batch))
        return;
    for (int j = 0; j < 9; ++j)
        box[j] = state->candidate[j];
}

} // namespace

Criterion::DevicePolicy internal::CellRule::bind(const CellState* state) const {
    return
        [state, rule = *this](const ConvergenceMetrics*, BigInt,
                              const int* enabled, Verdict* vote, void* stream) {
            cell_vote<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
                state, rule, enabled, vote);
        };
}

template <CellMode mode>
void CellRelax<mode>::build(const BuildContext& ctx) {
    double bulk = units::resolve_style_default(
        bulk_mod, ctx.runtime.units.ev_per_cubic_angstrom());
    if (!std::isfinite(P_target) || !std::isfinite(alpha0) || alpha0 < 0
        || (mode != Mode::joint && alpha0 == 0)
        || !(max_scale >= 0 && max_scale < 1) || !(bulk > 0)
        || !std::isfinite(bulk))
        throw std::invalid_argument("Invalid cell relaxation parameters");
    if constexpr (mode == Mode::aniso) {
        if (!(this->relax_x || this->relax_y || this->relax_z)
            || !ctx.runtime.host_box.ortho)
            throw std::invalid_argument("Anisotropic relaxation requires "
                                        "orthorhombic cell and active axis");
    }
    if constexpr (mode == Mode::joint) {
        if (!(this->atom_step > 0) || !std::isfinite(this->atom_step))
            throw std::invalid_argument("Invalid joint atom step");
    }
    ATV_CUDA_CHECK(device_malloc(&run_.device, sizeof(CellState)));
    ATV_CUDA_CHECK(cudaMemset(run_.device, 0, sizeof(CellState)));
}

template <CellMode mode>
void CellRelax<mode>::launch(const LaunchContext& ctx) {
    using Phase = ATV::minimizer::Phase;
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& f = ctx.frame;
    int n = f.n_atoms(), grid = grid_size(n);
    auto* state = run_.device;
    if (!ctx.runtime.opt.batch)
        throw std::logic_error("Cell relaxation requires CUDA Minimize");
    auto* batch = ctx.runtime.opt.batch->device;
    auto* fault = f.force_fault;
    Parameters p{P_target,
                 alpha0,
                 max_scale,
                 units::resolve_style_default(
                     bulk_mod, ctx.runtime.units.ev_per_cubic_angstrom()),
                 ctx.runtime.units.pressure.scale(),
                 0,
                 run_.stop_on_nan,
                 mode == Mode::aniso,
                 {true, true, true}};
    if constexpr (mode == Mode::joint)
        p.atom_step = this->atom_step;
    if constexpr (mode == Mode::aniso) {
        p.active[0] = this->relax_x;
        p.active[1] = this->relax_y;
        p.active[2] = this->relax_z;
    }
    if (ctx.at(Phase::line_search)) {
        atoms_k<Pass::trial><<<grid, kDefaultBlock, 0, stream>>>(
            f.atoms, n, state, batch, p.atom_step, fault);
        finish_norm<true><<<1, 1, 0, stream>>>(state, batch, n, fault);
        atoms_k<Pass::commit><<<grid, kDefaultBlock, 0, stream>>>(
            f.atoms, n, state, batch, p.atom_step, fault);
        commit_cell<<<1, 1, 0, stream>>>(state, f.box, batch, fault);
    } else {
        bool search = ctx.at(Phase::search_direction);
        if (!search || mode == Mode::joint) {
            atoms_k<Pass::force><<<grid, kDefaultBlock, 0, stream>>>(
                f.atoms, n, state, batch, 0, fault);
            finish_norm<false><<<1, 1, 0, stream>>>(state, batch, n, fault);
        }
        pressure_k<<<1, 1, 0, stream>>>(state, f.scalars, ctx.runtime.host_box,
                                        p, batch, search, fault);
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}
template <CellMode mode>
void CellRelax<mode>::on_retrieve(const BuildContext&) {
    CellState result{};
    ATV_CUDA_CHECK(cudaMemcpy(&result, run_.device, sizeof(result),
                              cudaMemcpyDeviceToHost));
    if (result.invalid)
        throw std::runtime_error("Nonfinite cell step or invalid volume");
    run_.pressure = result.pressure;
    run_.residual = result.residual;
    run_.metrics = result.metrics;
}
template <CellMode mode>
void CellRelax<mode>::destroy(const DestroyContext&) {
    ATV_CUDA_CHECK(cudaFree(run_.device));
    run_.device = nullptr;
}
template class CellRelax<CellMode::iso>;
template class CellRelax<CellMode::aniso>;
template class CellRelax<CellMode::joint>;
} // namespace ATV::cuda::minimizer
