#include "atomiverse/core/path/internal/dimer.h"
#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include "atomiverse/cuda/path/dimer.cuh"
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace ATV::cuda::path {
namespace {
using namespace ATV::path::internal;
using Handle = cudaGraphConditionalHandle;
using Phase = ATV::evaluate::Phase;

constexpr int chunk_size = 8;
static_assert(chunk_size <= minimizer::internal::TraceBlock::capacity);

struct State {
    DimerAngles rotation;
    double dot, projected_norm2, angle, scale, force;
    int rotations;
    BigInt iterations, cap;
    bool failed;
    driver::internal::DeviceVerdict decision;
    ConvergenceMetrics metrics;
    long long step;
    SystemScalars physical;
};

// The saddle requirement needs the rotation sample in addition to the
// generic metrics. Fuse its vote into the device fold before translation.
class Saddle final : public Criterion {
  public:
    std::string name() const override { return "dimer_saddle"; }
    bool contributes_to_convergence() const override { return true; }
    Verdict verdict(const LoopState&) override {
        throw std::logic_error("Dimer saddle requires device rotation data");
    }
    __device__ static Verdict vote(const State& sample, double force_tol,
                                   double rotation_tol) {
        return sample.rotation.at_saddle(sample.force, force_tol, rotation_tol)
                   ? Verdict::Converged
                   : Verdict::Continue;
    }
};

// Additional policies observe physical midpoint metrics before the old
// coordinates are overwritten. No endpoint contributes to the sample.
__global__ void measure(Frame f, int n, const double* previous, State* s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double f2 = 0, d2 = 0, dmax = 0;
    if (i < n) {
        auto a = f.atoms;
        pos_t* x[] = {a.x, a.y, a.z};
        pos_t* corr[] = {a.x_corr, a.y_corr, a.z_corr};
        fixed_t* words[] = {a.fx, a.fy, a.fz};
        for (int k = 0; k < 3; ++k) {
            double force = decode_force<double>(words[k][i]);
            f2 += force * force;
            if (s->iterations) {
                double dx =
                    load_position(x[k], corr[k], i) - previous[k * n + i];
                d2 += dx * dx;
                dmax = fmax(dmax, fabs(dx));
            }
        }
    }
    using Reduce = cub::BlockReduce<double, 256>;
    __shared__ Reduce::TempStorage temp;
    auto& m = s->metrics;
    double max2 = Reduce(temp).Reduce(f2, ::cuda::maximum<>{});
    if (!threadIdx.x)
        atomic_max_nonneg(&m.max_force, sqrt(max2));
    __syncthreads();
    double disp = Reduce(temp).Reduce(dmax, ::cuda::maximum<>{});
    if (!threadIdx.x)
        atomic_max_nonneg(&m.max_displacement, disp);
    __syncthreads();
    double sum = Reduce(temp).Sum(d2);
    if (!threadIdx.x)
        atomicAdd(&m.rms_displacement, sum);
}

__global__ void sample_metrics(State* s, int size, Handle outer) {
    auto& m = s->metrics;
    m.has_displacement = s->iterations != 0;
    m.energy_change =
        m.has_displacement ? fabs(s->physical.energy - m.energy) : 1e30;
    m.energy = s->physical.energy;
    m.rms_displacement = sqrt(m.rms_displacement / size);
    m.rms_force = sqrt(s->projected_norm2 / size);
    // DevicePolicy takes the iteration by value. Return to the submission
    // stream for its launches, without synchronizing or reading the sample.
    cudaGraphSetConditional(outer, 0);
}

__global__ void planar(Frame f, int n, double kx, double ky) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    auto a = f.atoms;
    double x = load_position(a.x, a.x_corr, i),
           y = load_position(a.y, a.y_corr, i);
    store_force(a.fx, i, -kx * x, f.force_fault);
    store_force(a.fy, i, ky * y, f.force_fault);
    atomicAdd(&f.scalars->energy, .5 * (kx * x * x - ky * y * y));
}

__global__ void check_result(Frame f, State* s) {
    if (!forces_consumable(f.force_fault, f.atoms.tag, s->iterations)
        || !isfinite(f.scalars->energy))
        s->failed = true;
}

// All search arrays use three contiguous planes in original Frame row order.
// The neighbor hierarchy sorts its private cluster slots only.
__global__ void midpoint(Frame f, int n, double* r, double* force,
                         fixed_t* packed, State* s, bool save) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if (!i) {
        if (save)
            s->physical = *f.scalars;
        else
            *f.scalars = s->physical;
    }
    auto a = f.atoms;
    pos_t* x[] = {a.x, a.y, a.z};
    pos_t* corr[] = {a.x_corr, a.y_corr, a.z_corr};
    fixed_t* words[] = {a.fx, a.fy, a.fz};
    for (int k = 0; k < 3; ++k) {
        int j = k * n + i;
        if (save) {
            r[j] = load_position(x[k], corr[k], i);
            packed[j] = words[k][i];
            force[j] = decode_force<double>(packed[j]);
        } else {
            store_position(x[k], corr[k], i, r[j]);
            words[k][i] = packed[j];
        }
    }
}
__global__ void displace(Frame f, int n, const double* r, const double* v,
                         double amount, const State* s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    auto a = f.atoms;
    const double scale = s->failed ? 0 : (amount == 0 ? s->scale : amount);
    store_position(a.x, a.x_corr, i, r[i] + scale * v[i]);
    store_position(a.y, a.y_corr, i, r[n + i] + scale * v[n + i]);
    store_position(a.z, a.z_corr, i, r[2 * n + i] + scale * v[2 * n + i]);
}
__global__ void difference(Frame f, int n, double* d, bool plus) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    fixed_t* words[] = {f.atoms.fx, f.atoms.fy, f.atoms.fz};
    for (int k = 0; k < 3; ++k) {
        int j = k * n + i;
        double value = decode_force<double>(words[k][i]);
        d[j] = plus ? value : d[j] - value;
    }
}
struct Product {
    const double *a, *b;
    __host__ __device__ double operator()(int j) const { return a[j] * b[j]; }
};
__global__ void project(int size, const double* input, const double* mode,
                        double* out, State* s, double factor) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double value = 0;
    if (j < size) {
        value = input[j] - factor * s->dot * mode[j];
        out[j] = value;
    }
    using Reduce = cub::BlockReduce<double, 256>;
    __shared__ Reduce::TempStorage temp;
    double sum = Reduce(temp).Sum(value * value);
    if (!threadIdx.x)
        atomicAdd(&s->projected_norm2, sum);
}
__global__ void rotate(int size, const double* mode, const double* p,
                       double* out, const State* s) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < size)
        out[j] = cos(s->angle) * mode[j]
                 + sin(s->angle) / s->rotation.residual * p[j];
}
__global__ void normalize(int size, double* mode, const State* s) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < size)
        mode[j] /= sqrt(s->dot);
}
__global__ void initialize(State* s, BigInt cap, int* enabled) {
    s->cap = cap;
    *enabled = 1;
}
__global__ void enter_chunk(State* s, int* enabled, Handle outer) {
    // A queued successor must not touch the accepted midpoint.
    if (s->failed)
        *enabled = 0;
    if (*enabled) {
        s->metrics.max_force = 0;
        s->metrics.max_displacement = 0;
        s->metrics.rms_displacement = 0;
    }
    cudaGraphSetConditional(outer, *enabled);
}
__global__ void finish_iteration(const State* s, int* enabled, Handle outer) {
    // The translated midpoint evaluation can itself fail.
    *enabled = !s->failed && s->decision.result() == Verdict::Continue
               && s->iterations < s->cap;
    if (outer)
        cudaGraphSetConditional(outer,
                                *enabled && s->iterations % chunk_size != 0);
}
__global__ void reset(State* s, Handle inner) {
    s->rotations = 0;
    cudaGraphSetConditional(inner, !s->failed);
}
__global__ void curvature(State* s, double delta, bool trial) {
    s->projected_norm2 = 0; // Next projection measures the rotational residual.
    double c = -s->dot / (2 * delta);
    if (trial)
        s->angle = s->rotation.minimum_angle(s->angle, c);
    else
        s->rotation.curvature = c;
    if (!isfinite(c) || (trial && !isfinite(s->angle)))
        s->failed = true;
}
__global__ void decide_rotation(State* s, double delta, double tol, int cap,
                                Handle inner, Handle trial) {
    auto& r = s->rotation;
    r.residual = sqrt(s->projected_norm2);
    r.derivative = -r.residual / delta;
    if (!isfinite(r.derivative))
        s->failed = true;
    s->angle = r.trial_angle();
    bool again =
        !s->failed && s->rotations < cap && r.residual >= tol && s->angle != 0;
    if (again)
        ++s->rotations;
    else
        s->projected_norm2 = 0; // Next projection measures the reflected force.
    cudaGraphSetConditional(trial, again);
    cudaGraphSetConditional(inner, again);
}
__global__ void decide_translation(State* s, double dR, double f_tol,
                                   double rot_tol, Handle move,
                                   const int* enabled, const Verdict* votes,
                                   const bool* required, size_t count,
                                   size_t saddle) {
    if (!*enabled) {
        cudaGraphSetConditional(move, 0);
        return;
    }
    s->force = sqrt(s->projected_norm2);
    if (!isfinite(s->force))
        s->failed = true;
    driver::internal::DeviceVerdict decision;
    for (size_t i = 0; i < count; ++i) {
        if (i == saddle)
            decision.add(i, Saddle::vote(*s, f_tol, rot_tol), true);
        else
            decision.add(i, votes[i], required[i]);
    }
    s->decision = decision;
    ++s->iterations;
    bool search = !s->failed && decision.result() == Verdict::Continue;
    bool translate = search && s->force > 0;
    if (translate)
        s->scale = translation(dR, s->force) / s->force;
    cudaGraphSetConditional(move, translate);
}

struct Search {
    Backend& backend;
    cudaStream_t stream, side{};
    const long long* previous_step;
    cudaGraph_t graph{}, translation_graph{};
    cudaGraphExec_t exec{}, translation_exec{};
    State* s{};
    double* arrays{};
    fixed_t* packed{};
    void* temp{};
    size_t bytes{};
    minimizer::internal::Batch batch;
    bool capturing = false, pending = false;

    explicit Search(Backend& b)
        : backend(b), stream(static_cast<cudaStream_t>(b.context().stream)),
          previous_step(b.context().device_step) {}
    ~Search() {
        if (capturing) {
            cudaGraph_t discard{};
            cudaStreamEndCapture(stream, &discard);
        }
        if (pending) // Error path only. Callbacks borrow batch storage.
            cudaStreamSynchronize(stream);
        backend.context().device_step = previous_step;
        if (translation_exec)
            cudaGraphExecDestroy(translation_exec);
        if (translation_graph)
            cudaGraphDestroy(translation_graph);
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        if (side)
            cudaStreamDestroy(side);
        cudaFree(temp);
        cudaFree(packed);
        cudaFree(arrays);
        cudaFree(s);
    }
    void begin(cudaGraph_t body, cudaGraphNode_t* dep = nullptr) {
        ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
            stream, body, dep, nullptr, dep ? 1 : 0,
            cudaStreamCaptureModeThreadLocal));
        capturing = true;
    }
    void end() {
        cudaGraph_t captured{};
        capturing = false;
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
    }
    cudaGraph_t loop(cudaGraph_t parent, Handle handle, cudaGraphNode_t& node) {
        cudaStreamCaptureStatus status;
        const cudaGraphNode_t* tails = nullptr;
        size_t count = 0;
        ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(
            stream, &status, nullptr, nullptr, &tails, nullptr, &count));
        std::vector<cudaGraphNode_t> deps(tails, tails + count);
        end();
        cudaGraphNodeParams p{};
        p.type = cudaGraphNodeTypeConditional;
        p.conditional.type = cudaGraphCondTypeWhile;
        p.conditional.handle = handle;
        p.conditional.size = 1;
        ATV_CUDA_CHECK(cudaGraphAddNode(&node, parent, deps.data(), nullptr,
                                        deps.size(), &p));
        return p.conditional.phGraph_out[0];
    }
    State run(const Dimer& d, BigInt cap, double kx, double ky,
              const std::vector<Criterion*>& criteria) {
        const size_t count = criteria.size();
        const bool extra = count > 1;
        size_t saddle = count;
        std::vector<Criterion::DevicePolicy> policies(count);
        auto required = std::make_unique<bool[]>(count);
        for (size_t i = 0; i < count; ++i) {
            required[i] = criteria[i]->contributes_to_convergence();
            if (dynamic_cast<Saddle*>(criteria[i])) {
                saddle = i;
                continue;
            }
            policies[i] = criteria[i]->device_policy();
            if (!policies[i] || !criteria[i]->default_bindings().empty())
                throw std::invalid_argument(
                    "Dimer: supply a device policy without phase bindings for "
                    + criteria[i]->name());
        }
        if (extra) {
            ATV_CUDA_CHECK(
                device_malloc(&batch.votes, count * sizeof(Verdict)));
            ATV_CUDA_CHECK(
                device_malloc(&batch.requirements, count * sizeof(bool)));
            ATV_CUDA_CHECK(cudaMemcpyAsync(batch.requirements, required.get(),
                                           count * sizeof(bool),
                                           cudaMemcpyHostToDevice, stream));
        }
        Frame& f = backend.frame();
        const int n = f.n_atoms(), size = 3 * n;
        const int atoms = (n + 255) / 256, blocks = (size + 255) / 256;
        ATV_CUDA_CHECK(device_malloc(&s, sizeof(State)));
        ATV_CUDA_CHECK(device_malloc(&arrays, 6ULL * size * sizeof(double)));
        ATV_CUDA_CHECK(device_malloc(&packed, size * sizeof(fixed_t)));
        double *r = arrays, *force = r + size, *mode = force + size,
               *p = mode + size, *trial = p + size, *work = trial + size;
        auto products = [](const double* a, const double* b) {
            return thrust::make_transform_iterator(
                thrust::make_counting_iterator(0), Product{a, b});
        };
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(
            nullptr, bytes, products(mode, mode), &s->dot, size, stream));
        ATV_CUDA_CHECK(device_malloc(&temp, bytes));
        ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        std::vector<double> host(size), planes(size);
        initial_mode(host, n, d.seed, kx != 0);
        for (int j = 0; j < size; ++j)
            planes[(j % 3) * n + j / 3] = host[j];
        ATV_CUDA_CHECK(cudaMemcpyAsync(mode, planes.data(),
                                       size * sizeof(double),
                                       cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(s, 0, sizeof(State), stream));
        batch.prepare(false, stream);
        int* enabled = &batch.device->enabled;
        initialize<<<1, 1, 0, stream>>>(s, cap, enabled);
        // No MD clock advance for any static evaluation, including probes.
        auto& ctx = backend.context();
        ctx.device_step = &s->step;
        auto evaluate = [&](cudaStream_t lane) {
            struct Restore {
                Context& ctx;
                void* stream;
                ~Restore() { ctx.stream = stream; }
            } restore{ctx, ctx.stream};
            ctx.stream = lane;
            backend.execute_phases(0, 0, slot_of(Phase::finalize));
            if (kx)
                planar<<<atoms, 256, 0, lane>>>(f, n, kx, ky);
            check_result<<<1, 1, 0, lane>>>(f, s);
        };
        auto dot = [&](cudaStream_t lane, double* a, double* b) {
            ATV_CUDA_CHECK(cub::DeviceReduce::Sum(temp, bytes, products(a, b),
                                                  &s->dot, size, lane));
        };
        auto endpoints = [&](cudaStream_t lane, double* direction,
                             double* diff) {
            for (int sign : {1, -1}) {
                displace<<<atoms, 256, 0, lane>>>(f, n, r, direction,
                                                  sign * d.delta, s);
                evaluate(lane);
                difference<<<atoms, 256, 0, lane>>>(f, n, diff, sign == 1);
            }
            dot(lane, diff, direction);
        };
        auto turn = [&](cudaStream_t lane, double* out) {
            rotate<<<blocks, 256, 0, lane>>>(size, mode, p, out, s);
            dot(lane, out, out);
            normalize<<<blocks, 256, 0, lane>>>(size, out, s);
        };
        // The setup evaluation warms the list and supplies the first midpoint.
        evaluate(stream);
        for (auto* component : d.plan().components())
            if (!dynamic_cast<Criterion*>(component)
                && !component->graph_capturable())
                throw std::invalid_argument("Dimer: not graph capturable: "
                                            + component->name());
        ATV_CUDA_CHECK(cudaGraphCreate(&graph, 0));
        Handle outer, inner;
        cudaGraphNode_t outer_node, inner_node;
        ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
            &outer, graph, 0, cudaGraphCondAssignDefault));
        begin(graph);
        enter_chunk<<<1, 1, 0, stream>>>(s, enabled, outer);
        auto body = loop(graph, outer, outer_node);
        ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
            &inner, body, 0, cudaGraphCondAssignDefault));
        begin(body);
        if (extra)
            measure<<<atoms, 256, 0, stream>>>(f, n, r, s);
        midpoint<<<atoms, 256, 0, stream>>>(f, n, r, force, packed, s, true);
        reset<<<1, 1, 0, stream>>>(s, inner);
        begin(loop(body, inner, inner_node));
        endpoints(stream, mode, p);
        curvature<<<1, 1, 0, stream>>>(s, d.delta, false);
        project<<<blocks, 256, 0, stream>>>(size, p, mode, p, s, 1);
        graph_capture::splice_if(
            stream, side,
            [&](Handle gate) {
                decide_rotation<<<1, 1, 0, stream>>>(
                    s, d.delta, d.rot_tol, d.max_rotations, inner, gate);
            },
            [&](cudaStream_t lane) {
                turn(lane, trial);
                endpoints(lane, trial, work);
                curvature<<<1, 1, 0, lane>>>(s, d.delta, true);
                turn(lane, mode);
            });
        end();
        begin(body, &inner_node);
        midpoint<<<atoms, 256, 0, stream>>>(f, n, r, force, packed, s, false);
        dot(stream, force, mode);
        project<<<blocks, 256, 0, stream>>>(size, force, mode, work, s, 2);
        if (extra) {
            sample_metrics<<<1, 1, 0, stream>>>(s, size, outer);
            end();
            ATV_CUDA_CHECK(cudaGraphCreate(&translation_graph, 0));
            begin(translation_graph);
        }
        graph_capture::splice_if(
            stream, side,
            [&](Handle gate) {
                decide_translation<<<1, 1, 0, stream>>>(
                    s, d.dR, d.f_tol, d.rot_tol, gate, enabled, batch.votes,
                    batch.requirements, count, saddle);
            },
            [&](cudaStream_t lane) {
                displace<<<atoms, 256, 0, lane>>>(f, n, r, work, 0, s);
                evaluate(lane);
            });
        finish_iteration<<<1, 1, 0, stream>>>(s, enabled,
                                              extra ? Handle{} : outer);
        end();
        ATV_CUDA_CHECK(cudaGetLastError());
        ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        if (extra)
            ATV_CUDA_CHECK(
                cudaGraphInstantiate(&translation_exec, translation_graph, 0));
        pending = true;
        BigInt remaining = cap;
        while (remaining > 0) {
            const auto count =
                batch.next_chunk(std::min<BigInt>(remaining, chunk_size));
            if (!count)
                break;
            if (extra) {
                for (BigInt j = 0; j < count; ++j) {
                    ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
                    for (size_t i = 0; i < policies.size(); ++i)
                        if (i != saddle)
                            policies[i](&s->metrics, cap - remaining + j,
                                        enabled, batch.votes + i, stream);
                    ATV_CUDA_CHECK(cudaGraphLaunch(translation_exec, stream));
                }
            } else {
                ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
            }
            batch.publish(stream);
            remaining -= count;
        }
        // Reflection is orthogonal. The physical norm also covers the final
        // translated point when the budget runs out before another rotation.
        midpoint<<<atoms, 256, 0, stream>>>(f, n, r, force, packed, s, true);
        dot(stream, force, force);
        State result{};
        ATV_CUDA_CHECK(cudaMemcpyAsync(&result, s, sizeof(State),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        pending = false;
        return result;
    }
};
} // namespace

Dimer::Dimer(double separation, double step, int rotations, double rotation_tol,
             double force_tol, std::uint64_t initial_seed)
    : delta(separation), dR(step), max_rotations(rotations),
      rot_tol(rotation_tol), f_tol(force_tol), seed(initial_seed) {
    validate_search(delta, dR, rot_tol, f_tol, max_rotations);
    on(Phase::prepare).add(ZeroForces{}, -1000);
    on(Phase::prepare).add(ZeroEnergy{}, -999);
    on(Phase::prepare).add(ZeroStress{}, -998);
}
void Dimer::use_inverted_harmonic(double kx, double ky) {
    if (!(kx > 0 && ky > 0 && std::isfinite(kx) && std::isfinite(ky)))
        throw std::invalid_argument(
            "Dimer: expected finite positive spring constants");
    kx_ = kx;
    ky_ = ky;
}
void Dimer::install_defaults() {
    for (auto* criterion : criteria_)
        if (dynamic_cast<Saddle*>(criterion))
            return;
    add_criterion(Saddle{});
}
void Dimer::validate_components() const {
    auto scan = scan_pending_infra_();
    if (kx_ && scan.has_force)
        throw std::invalid_argument(
            "Dimer: choose either planar or mounted forces");
    if (!kx_)
        require_force();
    throw_if_missing_neighbor_list_(scan, "cuda::path::Dimer",
                                    "Use set_neighbor.");
}
BigInt Dimer::run(cpu::Frame& frame, BigInt max_iter) {
    mutable_outer_status().reset();
    validate_search(delta, dR, rot_tol, f_tol, max_rotations);
    if (max_iter < 1 || frame.nlocal() < 1
        || frame.nlocal() > (INT_MAX - 255) / 3)
        throw std::invalid_argument(
            "Dimer: invalid atom count or iteration budget");
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        for (int i = 0; i < frame.nlocal(); ++i)
            if (!std::isfinite(frame.span(key)[i]))
                throw std::domain_error("Dimer: nonfinite position");
    build();
    for (auto& slot : plan().slots)
        for (auto& op : slot.ops)
            if (op.scheduling == Scheduling::deferrable
                || slot.phase == slot_of(Phase::finalize) || op.frequency > 1)
                throw std::invalid_argument(
                    "Dimer: only synchronous force phases at every evaluation "
                    "are supported");
    try {
        setup_pass(frame);
        State result;
        {
            DispatchGuard guard{*this};
            result =
                Search(*backend_).run(*this, max_iter, kx_, ky_, criteria_);
        }
        if (result.failed || !std::isfinite(result.dot))
            throw std::domain_error("Dimer: invalid device evaluation");
        metrics_ = result.metrics;
        publish_verdict_(result.decision);
        teardown_pass(frame);
        force_ = std::sqrt(result.dot);
        return result.iterations;
    } catch (...) {
        try {
            backend_->shutdown();
        } catch (...) {
        }
        built_plugins_.clear();
        throw;
    }
}
} // namespace ATV::cuda::path
