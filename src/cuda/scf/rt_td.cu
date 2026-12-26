#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/compat/cub/device/device_reduce.cuh"
#include "atomiverse/cuda/device/compat/cublas_v2.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/scf/internal/rt_moments.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/rt_td.cuh"

namespace ATV::cuda::scf {
#if CUDART_VERSION >= 12040 && !defined(ATV_GPU_HIP)
namespace {
using Z = cuDoubleComplex;
constexpr int threads = 256;
struct alignas(16) Control {
    BigInt index;
    int parts, remaining;
    int fault;
};

__global__ void initialize(int n, const double* orbitals, Z* c, Z* q,
                           const double* position, double3 kick, Z* f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int nn = n * n;
    if (i >= nn)
        return;
    c[i] = {orbitals[i], 0};
    q[i] = {double(i % n == i / n), 0};
    f[i] = {kick.x * position[i] + kick.y * position[nn + i]
                + kick.z * position[2 * nn + i],
            0};
}

__global__ void phase(int size, int n, const double* eps, double dt, Z* q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        double sine, cosine;
        sincos(-eps[i % n] * dt, &sine, &cosine);
        Z v = q[i];
        q[i] = {cosine * v.x - sine * v.y, sine * v.x + cosine * v.y};
    }
}

// A tile owns 32 consecutive rows of one column. Eight lanes per row
// partition the density. Both integral streams are contiguous across rows.
__global__ void fock(int n, const double* eri, const double* core, const Z* p,
                     Z* f) {
    __shared__ Z partial[8][32];
    int x = threadIdx.x, y = threadIdx.y, i = blockIdx.x * 32 + x,
        j = blockIdx.y;
    int nn = n * n;
    Z sum{};
    if (i < n) {
        for (int kl = blockIdx.z * 8 + y; kl < nn; kl += gridDim.z * 8) {
            int k = kl % n, l = kl / n;
            double direct = eri[i + j * n + kl * nn];
            double exchange = -.5 * eri[i + k * n + (j + l * n) * nn];
            Z weight = p[kl];
            sum.x += (direct + exchange) * weight.x;
            sum.y += exchange * weight.y;
        }
    }
    partial[y][x] = sum;
    __syncthreads();
    if (!y && i < n) {
        if (!blockIdx.z)
            sum.x += core[i + j * n];
        for (int lane = 1; lane < 8; ++lane) {
            sum.x += partial[lane][x].x;
            sum.y += partial[lane][x].y;
        }
        atomicAdd(&f[i + j * n].x, sum.x);
        atomicAdd(&f[i + j * n].y, sum.y);
    }
}

__global__ void row_norms(int n, const Z* h, double* rows) {
    using Reduce = cub::BlockReduce<double, threads>;
    __shared__ Reduce::TempStorage storage;
    int j = threadIdx.x;
    Z v = j < n ? h[blockIdx.x + j * n] : Z{};
    double sum = Reduce(storage).Sum(hypot(v.x, v.y));
    if (!j)
        rows[blockIdx.x] = isfinite(sum) ? sum : INFINITY;
}

__global__ void scale(const double* norm, double time, Control* control) {
    double count = ceil(2 * time * (*norm));
    if (!(count <= INT_MAX)) {
        control->fault = 1;
        count = 1;
    }
    control->remaining = control->parts = count > 1 ? int(count) : 1;
}

__global__ void repeat(Control* control, cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, --control->remaining > 0);
}

__device__ Z accumulate(Z& state, Z product, double factor) {
    Z term{factor * product.y, -factor * product.x};
    state.x += term.x;
    state.y += term.y;
    return term;
}

__global__ void add_term(int size, Z* state, Z* product, double time, int order,
                         const Control* control) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size)
        product[i] =
            accumulate(state[i], product[i], time / control->parts / order);
}

struct Invariants {
    double x, y, z, electrons, hermiticity, idempotency;
};
struct Combine {
    __device__ Invariants operator()(Invariants a, Invariants b) const {
        return {a.x + b.x,
                a.y + b.y,
                a.z + b.z,
                a.electrons + b.electrons,
                fmax(a.hermiticity, b.hermiticity),
                fmax(a.idempotency, b.idempotency)};
    }
};

__global__ void observe(int n, const Z* p, const Z* d, const Z* square,
                        const double* overlap, const double* r,
                        ATV::scf::internal::RTSnapshots layout,
                        const Control* control, Z* snapshots,
                        Invariants* values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, nn = n * n;
    if (i >= nn)
        return;
    int j = i / n + i % n * n;
    Z v = p[i];
    const BigInt slot = layout.slot(control->index);
    if (slot >= 0)
        snapshots[slot * nn + i] = v;
    values[i] = {v.x * r[i],
                 v.x * r[nn + i],
                 v.x * r[2 * nn + i],
                 v.x * overlap[j],
                 hypot(v.x - p[j].x, v.y + p[j].y),
                 hypot(square[i].x - 2 * d[i].x, square[i].y - 2 * d[i].y)};
}

__global__ void record(const Invariants* result, const double* nuclear,
                       BigInt count, Control* control, double* history) {
    auto total = *result;
    const BigInt index = control->index;
    double values[] = {nuclear[0] - total.x, nuclear[1] - total.y,
                       nuclear[2] - total.z, total.electrons,
                       total.hermiticity,    total.idempotency};
    for (int k = 0; k < 6; ++k) {
        history[k * count + index] = values[k];
        if (!isfinite(values[k]))
            control->fault = 1;
    }
    ++control->index;
}

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("RTTDHF cuBLAS error "
                                 + std::to_string(int(status)));
}

// Advance and sample together so each physical step replays one graph.
struct Propagator final : cuda::Component {
    Propagator(const SCFWorkspace& ws, double dt, BigInt steps, double3 kick,
               bool frozen, BigInt stride)
        : ws(ws), dt(dt), kick(kick), frozen(frozen), layout{steps, stride} {}

    std::string name() const override { return "rt_tdhf_advance_and_sample"; }
    const SCFWorkspace& ws;
    const double dt;
    const double3 kick;
    const bool frozen;
    const ATV::scf::internal::RTSnapshots layout;
    const BigInt count = layout.steps + 2, saved = layout.size();
    size_t bytes{};
    cudaStream_t stream;
    const int n = ws.n, nn = n * n, no = ws.n_occ,
              blocks = (nn + threads - 1) / threads;
    cublasHandle_t handle{};
    void* workspace{};
    Z* matrices{};
    internal::RTMoments moments;
    Invariants* values{};
    void* scratch{};
    cudaGraphExec_t impulse{};
    Control* control{};
    Control* host{};
    GraphRing graph;

    ~Propagator() override {
        graph.reset();
        if (handle)
            cublasDestroy(handle);
        if (workspace)
            cudaFree(workspace);
        if (matrices)
            cudaFree(matrices);
        if (impulse)
            cudaGraphExecDestroy(impulse);
        if (scratch)
            cudaFree(scratch);
        if (values)
            cudaFree(values);
        if (control)
            cudaFree(control);
        if (host)
            cudaFreeHost(host);
    }

    void product(Z* out, const Z* a, const Z* b, int cols, int inner,
                 cublasOperation_t left = CUBLAS_OP_N,
                 cublasOperation_t right = CUBLAS_OP_N, double factor = 1) {
        const Z alpha{factor, 0}, beta{};
        check_blas(cublasZgemm(handle, left, right, n, cols, inner, &alpha, a,
                               n, b, n, &beta, out, n));
    }

    void build(const cuda::BuildContext& ctx) override {
        stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        if (n <= 0 || n > threads || no <= 0 || no > n)
            throw std::invalid_argument(
                "RTTDHF inconsistent RHF basis or occupation");
        constexpr size_t limit = std::numeric_limits<size_t>::max() / 2;
        if (count > limit / (6 * sizeof(double))
            || saved > (limit - sizeof(Control)) / (nn * sizeof(Z)))
            throw std::length_error("RTTDHF output too large");
        bytes = sizeof(Control) + saved * nn * sizeof(Z)
                + 6 * count * sizeof(double);
        ATV_CUDA_CHECK(device_malloc(&control, bytes));
        ATV_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&host), bytes));
        ATV_CUDA_CHECK(cudaMemsetAsync(control, 0, sizeof(Control), stream));
        auto* snapshots = reinterpret_cast<Z*>(control + 1);
        auto* history = reinterpret_cast<double*>(snapshots + saved * nn);
        ATV_CUDA_CHECK(device_malloc(&values, (nn + 1) * sizeof(Invariants)));
        auto* rows = reinterpret_cast<double*>(values);
        size_t norm_bytes = 0, obs_bytes = 0;
        ATV_CUDA_CHECK(cub::DeviceReduce::Max(nullptr, norm_bytes, rows,
                                              rows + n, n, stream));
        ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(nullptr, obs_bytes, values,
                                                 values + nn, nn, Combine{},
                                                 Invariants{}, stream));
        ATV_CUDA_CHECK(
            device_malloc(&scratch, std::max(norm_bytes, obs_bytes)));
        ATV_CUDA_CHECK(device_malloc(&matrices, 11 * nn * sizeof(Z)));
        Z *c = matrices, *q = c + nn, *half = q + nn, *p = half + nn,
          *f = p + nn, *h = f + nn, *work = h + nn, *term = work + nn,
          *next = term + nn, *d = next + nn, *square = d + nn;
        check_blas(cublasCreate(&handle));
        check_blas(cublasSetStream(handle, stream));
#ifndef ATV_GPU_HIP
        constexpr size_t capacity = 4 * 1024 * 1024;
        ATV_CUDA_CHECK(device_malloc(&workspace, capacity));
        check_blas(cublasSetWorkspace(handle, workspace, capacity));
#endif
        moments.launch(ws, handle, stream);
        auto transform = [&] {
            product(work, f, c, n, n);
            product(h, c, work, n, n, CUBLAS_OP_C);
        };
        auto density = [&](Z* state) {
            product(work, c, state, no, n);
            product(p, work, work, n, no, CUBLAS_OP_N, CUBLAS_OP_C, 2);
        };
        auto action = [&](Z* state, double time) {
            row_norms<<<n, threads, 0, stream>>>(n, h, rows);
            ATV_CUDA_CHECK(cub::DeviceReduce::Max(scratch, norm_bytes, rows,
                                                  rows + n, n, stream));
            scale<<<1, 1, 0, stream>>>(rows + n, time, control);
            // End the parent segment and record the WHILE body on the same
            // stream so cuBLAS keeps its original stream and workspace.
            cudaStreamCaptureStatus status;
            cudaGraph_t parent{};
            const cudaGraphNode_t* tails = nullptr;
            size_t ntails = 0;
            ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(
                stream, &status, nullptr, &parent, &tails, nullptr, &ntails));
            std::vector<cudaGraphNode_t> deps(tails, tails + ntails);
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &parent));
            cudaGraphNodeParams params{};
            params.type = cudaGraphNodeTypeConditional;
            params.conditional.type = cudaGraphCondTypeWhile;
            params.conditional.size = 1;
            ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
                &params.conditional.handle, parent, 1,
                cudaGraphCondAssignDefault));
            cudaGraphNode_t node{};
            ATV_CUDA_CHECK(cudaGraphAddNode(&node, parent, deps.data(), nullptr,
                                            ntails, &params));
            ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
                stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                cudaStreamCaptureModeThreadLocal));
            ATV_CUDA_CHECK(cudaMemcpyAsync(term, state, n * no * sizeof(Z),
                                           cudaMemcpyDeviceToDevice, stream));
            for (int j = 1; j <= 16; ++j) {
                product(next, h, term, no, n);
                add_term<<<blocks, threads, 0, stream>>>(n * no, state, next,
                                                         time, j, control);
                std::swap(term, next);
            }
            repeat<<<1, 1, 0, stream>>>(control, params.conditional.handle);
            cudaGraph_t body{};
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &body));
            ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
                stream, parent, &node, nullptr, 1,
                cudaStreamCaptureModeThreadLocal));
        };
        auto sample = [&] {
            density(q);
            product(d, q, q, n, no, CUBLAS_OP_N, CUBLAS_OP_C, 2);
            product(square, d, d, n, n);
            observe<<<blocks, threads, 0, stream>>>(n, p, d, square, ws.S,
                                                    moments.position, layout,
                                                    control, snapshots, values);
            ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(scratch, obs_bytes, values,
                                                     values + nn, nn, Combine{},
                                                     Invariants{}, stream));
            record<<<1, 1, 0, stream>>>(values + nn, moments.nuclear, count,
                                        control, history);
        };
        auto rebuild = [&] {
            ATV_CUDA_CHECK(cudaMemsetAsync(f, 0, nn * sizeof(Z), stream));
            fock<<<dim3((n + 31) / 32, n, (nn + 511) / 512), dim3(32, 8), 0,
                   stream>>>(n, ws.ERI, ws.Hcore, p, f);
            transform();
        };
        initialize<<<blocks, threads, 0, stream>>>(n, ws.C, c, q,
                                                   moments.position, kick, f);
        sample();
        transform();
        auto capture = [&](bool initial) {
            cudaGraph_t parent{};
            ATV_CUDA_CHECK(cudaGraphCreate(&parent, 0));
            try {
                ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
                    stream, parent, nullptr, nullptr, 0,
                    cudaStreamCaptureModeThreadLocal));
                if (initial)
                    action(q, 1.);
                else if (frozen)
                    phase<<<(n * no + threads - 1) / threads, threads, 0,
                            stream>>>(n * no, n, ws.eig, dt, q);
                else {
                    rebuild();
                    ATV_CUDA_CHECK(cudaMemcpyAsync(half, q, n * no * sizeof(Z),
                                                   cudaMemcpyDeviceToDevice,
                                                   stream));
                    action(half, dt * .5);
                    density(half);
                    rebuild();
                    action(q, dt);
                }
                sample();
                cudaGraph_t tail{};
                ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &tail));
            } catch (...) {
                cudaGraph_t discard{};
                cudaStreamEndCapture(stream, &discard);
                cudaGraphDestroy(parent);
                throw;
            }
            return parent;
        };
        auto initial = capture(true);
        auto status = cudaGraphInstantiate(&impulse, initial, 0);
        cudaGraphDestroy(initial);
        ATV_CUDA_CHECK(status);
        ATV_CUDA_CHECK(cudaGraphLaunch(impulse, stream));
        graph.build([&](int) { return capture(false); });
    }

    void launch(const cuda::LaunchContext&) override {
        ATV_CUDA_CHECK(graph.launch(stream));
    }

    ATV::scf::RTTrajectory retrieve() {
        ATV_CUDA_CHECK(cudaMemcpyAsync(host, control, bytes,
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (host->fault || host->index != count)
            throw std::runtime_error(
                "RTTDHF invalid propagation or exponential scaling overflow");
        ATV::scf::RTTrajectory trace{n, {}};
        trace.samples.resize(count);
        const auto* densities = reinterpret_cast<const Z*>(host + 1);
        const auto* data =
            reinterpret_cast<const double*>(densities + saved * nn);
        for (BigInt i = 0; i < count; ++i) {
            auto& s = trace.samples[i];
            s.time = i ? (i - 1) * dt : 0;
            for (int a = 0; a < 3; ++a)
                s.dipole[a] = data[a * count + i];
            s.electrons = data[3 * count + i];
            s.hermiticity = data[4 * count + i];
            s.idempotency = data[5 * count + i];
            if (const BigInt slot = layout.slot(i); slot >= 0) {
                const auto* snapshot = densities + slot * nn;
                s.density.reserve(nn);
                for (int j = 0; j < nn; ++j)
                    s.density.emplace_back(snapshot[j].x, snapshot[j].y);
            }
        }
        return trace;
    }
};

class Propagation final : public cuda::Driver<ATV::scf::Phase> {
    void validate_components() const override {}

  public:
    void run(cuda::Backend& backend, Propagator& step,
             ATV::scf::RTTrajectory& result) {
        auto& ctx = backend.context();
        auto& frame = backend.frame();
        on(ATV::scf::Phase::density).add_ref(step);
        build_borrowed_(ctx, frame);
        try {
            for (BigInt i = 0; i < step.layout.steps; ++i)
                step_borrowed_(ctx, frame, i);
            result = step.retrieve();
        } catch (...) {
            destroy_borrowed_(ctx, frame);
            throw;
        }
        destroy_borrowed_(ctx, frame);
    }
};
} // namespace
#endif

RTTDHF::RTTDHF(RHF& reference, double timestep, BigInt steps,
               std::array<double, 3> kick, bool frozen, BigInt stride)
    : reference_(reference), dt_(timestep), steps_(steps), kick_(kick),
      frozen_(frozen), stride_(stride) {
    ATV::scf::internal::validate_impulse(dt_, steps_, kick_, stride_);
}

ATV::scf::RTTrajectory RTTDHF::run(cpu::Frame& frame) const {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(
            frame, "electronic",
            [this](cpu::Frame& native) { return run(native); });
    if (reference_.level_shift != 0)
        throw std::invalid_argument(
            "RTTDHF requires unshifted canonical orbitals");
#if CUDART_VERSION >= 12040 && !defined(ATV_GPU_HIP)
    ATV::scf::RTTrajectory result;
    reference_.run_(frame, [&](const SCFWorkspace& ws, void*) {
        Propagator step{ws,      dt_,    steps_, {kick_[0], kick_[1], kick_[2]},
                        frozen_, stride_};
        Propagation{}.run(*reference_.backend_, step, result);
    });
    return result;
#else
    throw std::runtime_error("RTTDHF requires CUDA conditional graphs");
#endif
}
} // namespace ATV::cuda::scf
