/// @file cuda/semiempirical/nddo_graph.cu
/// @brief Capture one physical NDDO iteration for device-controlled replay.
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::semiempirical::internal {
namespace {
__global__ void decide(NddoMetrics* m, NddoMetrics* checks,
                       cudaGraphConditionalHandle loop) {
    m->decide(m->cap, m->dtol, m->etol);
    m->decision = {};
    m->decision.add(0, m->verdict, true);
    if (m->external) {
        m->values = {};
        m->publish(m->values);
    }
    if (checks)
        checks[m->iterations - 1] = *m;
    cudaGraphSetConditional(loop,
                            !m->external && m->verdict == Verdict::Continue);
}

__global__ void enter_iteration(const NddoMetrics* m,
                                cudaGraphConditionalHandle loop) {
    cudaGraphSetConditional(loop, m->enabled);
}

__global__ void add_vote(NddoMetrics* m, std::size_t index, bool required,
                         bool last) {
    if (!m->enabled)
        return;
    m->decision.add(index, m->vote, required);
    m->verdict = m->decision.result();
    if (last)
        m->enabled = m->verdict == Verdict::Continue;
}

// CUDA 13.0 XsyevBatched synchronizes its stream above this order,
// even when the reported host workspace is empty.
constexpr int capture_limit = 512;
constexpr int width = 32; // two equal block columns per Jacobi pivot
constexpr int half_width = width / 2;

struct BlockJacobi {
    int size;
    double *a, *vectors, *packed, *product, *pivots, *levels;
    int *info, *round, *more, *order;

    BlockJacobi(int n, double* storage) {
        size = ((n + width - 1) / width) * width;
        const std::size_t square = std::size_t(size) * size;
        a = storage;
        vectors = a + square;
        packed = vectors + square;
        product = packed + 2 * square;
        pivots = product + 2 * square;
        levels = pivots + width * size;
        info = reinterpret_cast<int*>(levels + size);
        round = info + size / width;
        more = round + 1;
        order = more + 1;
    }
    static std::size_t bytes(std::size_t size) {
        return (6 * size * size + (width + 1) * size) * sizeof(double)
               + (size / width + 2 + size) * sizeof(int);
    }

    // Round robin with block zero fixed. Keep the smaller eigenvalues
    // in the lower numbered block regardless of the current pairing.
    __device__ int index(int k) const {
        const int ring = 2 * size / width - 1;
        const int pair = k / width;
        const int left = pair ? 1 + (*round + pair) % ring : 0;
        const int right = 1 + (*round + ring - pair) % ring;
        return (k % width < half_width ? min(left, right) : max(left, right))
                   * half_width
               + k % half_width;
    }
};

// A fixed large padding value degrades the absolute accuracy of the
// physical eigenvalues in a mixed pivot. Bound the spectrum by ||F||_inf.
__global__ void padding_bound(int n, const double* f, double* bound) {
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage temp;
    const int j = blockIdx.x;
    double sum = 0.;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        sum += fabs(f[max(i, j) + n * min(i, j)]);
    sum = Reduce(temp).Sum(sum);
    if (!threadIdx.x && isfinite(sum))
        atomic_max_nonneg(bound, sum);
}

__global__ void initialize_basis(int n, double* c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
    if (i < n)
        c[i + j * n] = i == j;
}

__global__ void start_jacobi(BlockJacobi b, int n, const double* c,
                             NddoMetrics* metrics,
                             cudaGraphConditionalHandle loop) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
    if (i >= b.size)
        return;
    if (!i && !j) {
        *b.round = 0;
        *b.more = 0;
        cudaGraphSetConditional(loop, 1);
    }
    const auto k = i + std::size_t(j) * b.size;
    const double value = i < n && j < n ? b.packed[max(i, j) + n * min(i, j)]
                                        : (i == j ? 2. * b.levels[0] + 1. : 0.);
    if (!isfinite(value))
        atomicExch(&metrics->eigen_info, 1);
    b.a[k] = isfinite(value) ? value : 0.;
    b.vectors[k] = i < n && j < n ? c[i + n * j] : double(i == j);
}

__global__ void pack_pairs(BlockJacobi b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
    if (i >= b.size)
        return;
    int row = b.index(i), col = b.index(j);
    const auto k = i + std::size_t(j) * 2 * b.size;
    double x = b.a[row + std::size_t(col) * b.size];
    b.packed[k] = x;
    b.packed[k + b.size] = b.vectors[i + std::size_t(col) * b.size];
    if (i / width == j / width)
        b.pivots[i % width + j * width] = x;
}

__global__ void unpack_pairs(BlockJacobi b, NddoMetrics* m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
    bool more = false;
    if (i < b.size) {
        int row = b.index(i), col = b.index(j);
        const auto k = i + std::size_t(j) * 2 * b.size;
        // The solved pivot is diagonal. Avoid reintroducing roundoff
        // from multiplying it by both rotations.
        const double x =
            i / width == j / width ? (i == j ? b.levels[i] : 0.) : b.packed[k];
        b.a[row + std::size_t(col) * b.size] = x;
        b.vectors[i + std::size_t(col) * b.size] = b.product[k + b.size];
        if (!isfinite(x) || (i == j && b.info[i / width]))
            atomicExch(&m->eigen_info, 1);
        more = i != j && fabs(x) > 1.e-15;
    }
    if (__syncthreads_or(more) && !threadIdx.x)
        atomicExch(b.more, 1);
}

__global__ void repeat_jacobi(BlockJacobi b, NddoMetrics* m,
                              cudaGraphConditionalHandle loop) {
    ++*b.round;
    if (*b.more && *b.round >= 32 * (2 * b.size / width - 1))
        m->eigen_info = 1;
    cudaGraphSetConditional(loop, *b.more && !m->eigen_info);
    *b.more = 0;
}

// Rank the diagonal with original column as a tie break. O(N²), like
// the final gather. All padded columns lie above the molecular spectrum.
__global__ void rank_levels(BlockJacobi b, double* values, int n,
                            const NddoMetrics* metrics) {
    if (metrics->eigen_info)
        return;
    using Reduce = cub::BlockReduce<int, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage temp;
    int j = blockIdx.x;
    double level = b.a[std::size_t(j) * (b.size + 1)];
    int rank = 0;
    for (int i = threadIdx.x; i < b.size; i += blockDim.x) {
        double x = b.a[std::size_t(i) * (b.size + 1)];
        rank += x < level || (x == level && i < j);
    }
    rank = Reduce(temp).Sum(rank);
    if (!threadIdx.x && rank < n) {
        values[rank] = level;
        b.order[rank] = j;
    }
}

__global__ void gather_vectors(BlockJacobi b, int n, double* c,
                               const NddoMetrics* m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
    if (i < n)
        c[i + j * n] = m->eigen_info
                           ? double(i == j)
                           : b.vectors[i + std::size_t(b.order[j]) * b.size];
}

} // namespace

void NddoWorkspace::setup_solver() {
    check_solver(cusolverDnCreateParams(&solver_params));
    const int order = n <= capture_limit ? n : width;
    const int batches = (n + order - 1) / order;
    std::size_t host_bytes = 0;
    check_solver(cusolverDnXsyevBatched_bufferSize(
        solver, solver_params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
        order, CUDA_R_64F, c, order, CUDA_R_64F, eigenvalues, CUDA_R_64F,
        &eigen_bytes, &host_bytes, batches));
    if (host_bytes)
        throw std::runtime_error(
            "CUDA NDDO requires a device-only eigensolver");
    const auto extra =
        n > capture_limit ? BlockJacobi::bytes(order * batches) : 0;
    if (n > capture_limit) {
        cudaStream_t stream;
        check_blas(cublasGetStream(blas, &stream));
        initialize_basis<<<dim3(grid_size(n), n), kDefaultBlock, 0, stream>>>(
            n, c);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    if (eigen_bytes + extra)
        ATV_CUDA_CHECK(device_malloc(&eigen_work, eigen_bytes + extra));
}

void NddoWorkspace::diagonalize(cudaStream_t stream) {
    auto solve = [&](int order, int count, double* matrix, double* values,
                     int* info) {
        check_solver(cusolverDnXsyevBatched(
            solver, solver_params, CUSOLVER_EIG_MODE_VECTOR,
            CUBLAS_FILL_MODE_LOWER, order, CUDA_R_64F, matrix, order,
            CUDA_R_64F, values, CUDA_R_64F, eigen_work, eigen_bytes, nullptr, 0,
            info, count));
    };
    if (n <= capture_limit) {
        ATV_CUDA_CHECK(cudaMemcpyAsync(c, f, sizeof(double) * n * n,
                                       cudaMemcpyDeviceToDevice, stream));
        solve(n, 1, c, eigenvalues, &metrics->eigen_info);
        return;
    }
    BlockJacobi b(n, eigen_work + eigen_bytes / sizeof(double));
    const dim3 grid(grid_size(b.size), b.size);
    cudaStreamCaptureStatus status;
    cudaGraph_t body = nullptr;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &body));
    cudaGraphConditionalHandle inner;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
        &inner, body, 0, cudaGraphCondAssignDefault));
    ATV_CUDA_CHECK(
        cudaMemsetAsync(&metrics->eigen_info, 0, sizeof(int), stream));
    if (b.size != n) {
        ATV_CUDA_CHECK(cudaMemsetAsync(b.levels, 0, sizeof(double), stream));
        padding_bound<<<n, kDefaultBlock, 0, stream>>>(n, f, b.levels);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    // Start in the previous orthonormal basis. Only the lower triangle of
    // F is defined. Both scratch matrices are free until the first pairing.
    const double one = 1, zero = 0;
    check_blas(cublasDsymm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, n, n,
                           &one, f, n, c, n, &zero, b.product, n));
    check_blas(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, c, n,
                           b.product, n, &zero, b.packed, n));
    start_jacobi<<<grid, kDefaultBlock, 0, stream>>>(b, n, c, metrics, inner);
    const cudaGraphNode_t* tails = nullptr;
    std::size_t count = 0;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr,
                                            &tails, nullptr, &count));
    // start_jacobi is the single stream tail. Save it before ending capture.
    if (count != 1)
        throw std::logic_error("Unexpected Jacobi capture dependencies");
    const auto dependency = tails[0];
    cudaGraph_t captured = nullptr;
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
    cudaGraphNodeParams sweep{};
    sweep.type = cudaGraphNodeTypeConditional;
    sweep.conditional.type = cudaGraphCondTypeWhile;
    sweep.conditional.handle = inner;
    sweep.conditional.size = 1;
    cudaGraphNode_t node;
    ATV_CUDA_CHECK(
        cudaGraphAddNode(&node, body, &dependency, nullptr, count, &sweep));
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
        stream, sweep.conditional.phGraph_out[0], nullptr, nullptr, 0,
        cudaStreamCaptureModeThreadLocal));
    pack_pairs<<<grid, kDefaultBlock, 0, stream>>>(b);
    const int batches = b.size / width;
    solve(width, batches, b.pivots, b.levels, b.info);
    // Right multiply both A and V by the block diagonal rotation.
    // Left multiply only the upper (A) rows by its transpose.
    const int ld = 2 * b.size;
    check_blas(cublasDgemmStridedBatched(
        blas, CUBLAS_OP_N, CUBLAS_OP_N, ld, width, width, &one, b.packed, ld,
        ld * width, b.pivots, width, width * width, &zero, b.product, ld,
        ld * width, batches));
    check_blas(cublasDgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, width,
                                         b.size, width, &one, b.pivots, width,
                                         width * width, b.product, ld, width,
                                         &zero, b.packed, ld, width, batches));
    unpack_pairs<<<grid, kDefaultBlock, 0, stream>>>(b, metrics);
    repeat_jacobi<<<1, 1, 0, stream>>>(b, metrics, inner);
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
        stream, body, &node, nullptr, 1, cudaStreamCaptureModeThreadLocal));
    rank_levels<<<b.size, kDefaultBlock, 0, stream>>>(b, eigenvalues, n,
                                                      metrics);
    gather_vectors<<<dim3(grid_size(n), n), kDefaultBlock, 0, stream>>>(
        b, n, c, metrics);
    ATV_CUDA_CHECK(cudaGetLastError());
    // One polar Newton step removes first-order loss of orthogonality
    // accumulated across the rotations, including occupied-virtual overlap.
    check_blas(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, c, n,
                           c, n, &zero, b.a, n));
    ATV_CUDA_CHECK(cudaMemcpyAsync(b.vectors, c, sizeof(double) * n * n,
                                   cudaMemcpyDeviceToDevice, stream));
    const double minus_half = -0.5, three_halves = 1.5;
    check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &minus_half,
                           b.vectors, n, b.a, n, &three_halves, c, n));
}

void NddoWorkspace::setup_observers(const Plan<cuda::Component>& plan,
                                    int cap) {
    // Each slot already has one physical stage, run by the graph.
    const bool observed =
        std::any_of(plan.slots.begin(), plan.slots.end(),
                    [](const auto& slot) { return slot.ops.size() > 1; });
    if (observed ? check_capacity >= cap : !checks)
        return;
    invalidate_graph();
    if (checks)
        ATV_CUDA_CHECK(cudaFreeHost(checks));
    checks = device_checks = nullptr;
    check_capacity = 0;
    if (observed) {
        ATV_CUDA_CHECK(cudaHostAlloc(&checks, sizeof(NddoMetrics) * cap,
                                     cudaHostAllocMapped));
        ATV_CUDA_CHECK(cudaHostGetDevicePointer(&device_checks, checks, 0));
        check_capacity = cap;
    }
}

void NddoWorkspace::invalidate_graph() noexcept {
    if (graph)
        cudaGraphExecDestroy(graph);
    graph = nullptr;
    if (response_graph)
        cudaGraphExecDestroy(response_graph);
    response_graph = nullptr;
}

void NddoWorkspace::setup(const cuda::Frame& frame, cudaStream_t stream,
                          const Plan<cuda::Component>& plan, int cap,
                          const std::vector<cuda::Criterion*>& criteria) {
    setup_observers(plan, cap);
    policies.clear();
    host_poll = false;
    if (criteria.empty() || criteria.front() != &criterion)
        throw std::logic_error("CUDA NDDO requires its SCF criterion");
    for (std::size_t i = 1; i < criteria.size(); ++i) {
        policies.push_back({criteria[i]->device_policy(),
                            criteria[i]->contributes_to_convergence(),
                            criteria[i]});
        host_poll |= !policies.back().enqueue;
    }
    capture(frame, stream);
}

void NddoWorkspace::capture(const cuda::Frame& frame, cudaStream_t stream) {
    if (graph && x == frame.atoms.x && y == frame.atoms.y && z == frame.atoms.z)
        return;
    invalidate_graph();
    auto capture_loop = [&](cudaGraphExec_t& executable, bool response) {
        cudaGraph_t definition = nullptr;
        ATV_CUDA_CHECK(cudaGraphCreate(&definition, 0));
        try {
            cudaGraphConditionalHandle loop;
            ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
                &loop, definition, 1, cudaGraphCondAssignDefault));
            cudaGraphNodeParams params{};
            params.type = cudaGraphNodeTypeConditional;
            params.conditional.handle = loop;
            params.conditional.type = cudaGraphCondTypeWhile;
            params.conditional.size = 1;
            cudaGraphNode_t node;
            cudaGraphNode_t entry = nullptr;
            if (!response) {
                cudaKernelNodeParams gate{};
                gate.func = reinterpret_cast<void*>(enter_iteration);
                gate.gridDim = gate.blockDim = dim3(1);
                void* args[] = {&metrics, &loop};
                gate.kernelParams = args;
                ATV_CUDA_CHECK(cudaGraphAddKernelNode(&entry, definition,
                                                      nullptr, 0, &gate));
            }
            ATV_CUDA_CHECK(cudaGraphAddNode(&node, definition,
                                            entry ? &entry : nullptr, nullptr,
                                            entry ? 1 : 0, &params));
            ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
                stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                cudaStreamCaptureModeThreadLocal));
            cudaGraph_t captured = nullptr;
            try {
                if (response) {
                    rotate(frame, stream, loop);
                } else {
                    diagonalize(stream);
                    density(stream);
                    fock(frame, stream);
                    check(stream);
                    decide<<<1, 1, 0, stream>>>(metrics, device_checks, loop);
                    ATV_CUDA_CHECK(cudaGetLastError());
                }
            } catch (...) {
                cudaStreamEndCapture(stream, &captured);
                throw;
            }
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));

            ATV_CUDA_CHECK(cudaGraphInstantiate(&executable, definition, 0));
        } catch (...) {
            cudaGraphDestroy(definition);
            throw;
        }
        cudaGraphDestroy(definition);
    };
    try {
        capture_loop(graph, false);
        if (occupied < n)
            capture_loop(response_graph, true);
    } catch (...) {
        invalidate_graph();
        throw;
    }
    x = frame.atoms.x;
    y = frame.atoms.y;
    z = frame.atoms.z;
}

// A DevicePolicy takes the iteration by value. With extra criteria, replay
// one physical iteration per submission and publish only completed votes.
// Device votes can run one submission ahead: the entry gate predicates
// the entire next iteration off on a terminal vote. Host-only policies
// require the completed metrics before the next iteration can be submitted.
void NddoWorkspace::launch(const cuda::Context& ctx, const cuda::Frame& frame,
                           int cap) {
    if (!graph || n_atoms != frame.n_atoms() || x != frame.atoms.x
        || y != frame.atoms.y || z != frame.atoms.z
        || (checks && cap > check_capacity))
        throw std::logic_error(
            "Rebuild CUDA NDDO after changing storage or observer capacity");
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    prepare(frame, stream, cap);
    if (policies.empty()) {
        ATV_CUDA_CHECK(cudaGraphLaunch(graph, stream));
        retrieve_metrics(ctx);
    } else {
        outstanding = 0;
        terminal = false;
        for (int step = 0; step < cap; ++step) {
            {
                std::unique_lock lock(mutex);
                completed.wait(lock, [&] { return outstanding < 2; });
                if (terminal)
                    break;
                ++outstanding;
            }
            ATV_CUDA_CHECK(cudaGraphLaunch(graph, stream));
            if (!host_poll) {
                for (std::size_t i = 0; i < policies.size(); ++i) {
                    const auto& policy = policies[i];
                    policy.enqueue(&metrics->values, step, &metrics->enabled,
                                   &metrics->vote, ctx.stream);
                    add_vote<<<1, 1, 0, stream>>>(metrics, i + 1,
                                                  policy.required,
                                                  i + 1 == policies.size());
                    ATV_CUDA_CHECK(cudaGetLastError());
                }
                ATV_CUDA_CHECK(cudaMemcpyAsync(&host_metrics->enabled,
                                               &metrics->enabled, sizeof(int),
                                               cudaMemcpyDeviceToHost, stream));
            } else {
                ATV_CUDA_CHECK(cudaMemcpyAsync(host_metrics, metrics,
                                               sizeof(NddoMetrics),
                                               cudaMemcpyDeviceToHost, stream));
            }
            ATV_CUDA_CHECK(cudaLaunchHostFunc(
                stream,
                [](void* data) {
                    auto& w = *static_cast<NddoWorkspace*>(data);
                    std::lock_guard lock(w.mutex);
                    --w.outstanding;
                    w.terminal = !w.host_metrics->enabled;
                    w.completed.notify_one();
                },
                this));
            if (host_poll) {
                std::unique_lock lock(mutex);
                completed.wait(lock, [&] { return outstanding == 0; });
                lock.unlock();
                // Criterion's empty policy selects host polling for the whole plan.
                auto& m = *host_metrics;
                const LoopState state{step, frame, ctx, m.values};
                for (std::size_t i = 0; i < policies.size(); ++i)
                    m.decision.add(i + 1, policies[i].criterion->verdict(state),
                                   policies[i].required);
                m.verdict = m.decision.result();
                if (m.verdict != Verdict::Continue)
                    break;
            }
        }
        if (!host_poll)
            retrieve_metrics(ctx);
    }
    result.iterations = host_metrics->iterations;
    host_metrics->publish(*ctx.loop.metrics);
    if (host_metrics->valid)
        record_energy(host_metrics->energy);
}
} // namespace ATV::cuda::semiempirical::internal
