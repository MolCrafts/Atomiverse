/// @file cuda/semiempirical/nddo_graph.cu
/// @brief Capture one physical NDDO iteration for device-controlled replay.
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_forces.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cuda::semiempirical::internal {
namespace {
__global__ void decide(NddoMetrics* m, NddoMetrics* checks,
                       cudaGraphConditionalHandle loop) {
    begin_vote(*m);
    if (m->external) {
        m->values = {};
        m->publish(m->values);
    }
    if (checks)
        checks[m->iterations - 1] = *m;
    cudaGraphSetConditional(loop,
                            !m->external && m->verdict == Verdict::Continue);
}

__global__ void enter_iteration(NddoMetrics* m, cudaGraphConditionalHandle loop,
                                bool response) {
    if (!response && (m->core_error || m->pair_error)) {
        m->enabled = 0;
        m->verdict = Verdict::Stop;
        m->decision.add(0, Verdict::Stop, true);
    }
    cudaGraphSetConditional(loop, response ? m->verdict == Verdict::Converged
                                                 && !m->rotation_error
                                           : m->enabled);
}

__global__ void add_vote(NddoMetrics* m, std::size_t index, bool required,
                         bool last) {
    if (!m->enabled)
        return;
    m->decision.add(index, m->vote, required);
    m->verdict = m->decision.result();
    if (last) {
        if (m->iterations == m->cap && m->verdict == Verdict::Continue) {
            m->decision.add(0, Verdict::Stop, true);
            m->verdict = Verdict::Stop;
        }
        m->enabled = m->verdict == Verdict::Continue;
    }
}

// CUDA 13.0 XsyevBatched synchronizes its stream above this order,
// even when the reported host workspace is empty.
constexpr int capture_limit = 512;
constexpr int width = 32; // two equal block columns per Jacobi pivot
constexpr int half_width = width / 2;

constexpr int history = 6; // CPU NDDOSolver::extrapolate_fock_

// Newest first, so the Pulay singular-system fallback always selects slot 0.
// Reset on the first physical projector of every solve, including warm starts.
__global__ void record_commutator(int n, const NddoMetrics* metrics,
                                  const double* fp, const double* f,
                                  double* errors, double* focks) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t nn = n * n;
    if (k >= nn)
        return;
    const int i = k % n, j = k / n;
    const double error = fp[k] - fp[j + i * n];
    const double value = f[max(i, j) + min(i, j) * n];
    for (int h = history - 1; h > 0; --h) {
        errors[k + h * nn] =
            metrics->iterations > h ? errors[k + (h - 1) * nn] : error;
        focks[k + h * nn] =
            metrics->iterations > h ? focks[k + (h - 1) * nn] : value;
    }
    errors[k] = error;
    focks[k] = value;
}

// Eliminate c[0] via sum(c) = 1. The remaining Gram matrix is that of
// R_i - R_0, so an unpivoted Cholesky solve suffices for independent
// differences. This constant (at most 5 by 5) system stays in the graph:
// cuSOLVER LU introduces allocation nodes forbidden in conditional bodies.
__global__ void pulay_weights(const NddoMetrics* metrics, const double* gram,
                              double* weights) {
    const int count = min(history, metrics->iterations);
    weights[0] = 1.;
    for (int i = 1; i < history; ++i)
        weights[i] = 0.;
    double l[history][history], x[history];
    for (int i = 1; i < count; ++i) {
        double rhs = gram[0] - gram[i];
        for (int j = 1; j <= i; ++j) {
            double v = gram[i + j * history] - gram[i] - gram[j] + gram[0];
            for (int k = 1; k < j; ++k)
                v -= l[i][k] * l[j][k];
            if (i == j) {
                if (!(v > 1.e-14 * (gram[i + i * history] + gram[0])))
                    return;
                l[i][i] = sqrt(v);
            } else {
                l[i][j] = v / l[j][j];
                rhs -= l[i][j] * x[j];
            }
        }
        x[i] = rhs / l[i][i];
    }
    for (int i = count - 1; i > 0; --i) {
        for (int j = i + 1; j < count; ++j)
            x[i] -= l[j][i] * x[j];
        x[i] /= l[i][i];
        if (!isfinite(x[i]))
            return;
    }
    for (int i = 1; i < count; ++i) {
        weights[i] = x[i];
        weights[0] -= x[i];
    }
}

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
               + ((size / width + 3 + size) / 2) * sizeof(double);
    }

    static constexpr std::size_t blas_bytes = 4 * 1024 * 1024;
    static std::size_t blas_offset(int n, std::size_t eigen_bytes) {
        const auto size = ((n + width - 1) / width) * width;
        const auto end =
            eigen_bytes + bytes(size) + 2 * history * sizeof(double) * n * n;
        return (end + 255) / 256 * 256;
    }

    // Round robin with block zero fixed. Keep the smaller eigenvalues
    // in the lower numbered block regardless of the current pairing.
    __device__ int index(int k) const {
        const int ring = 2 * size / width - 1;
        const int pair = k / width;
        // Visit consecutive anti-diagonals. The ring has odd length, so
        // adding it to an odd round allows exact division by two. The ring
        // indices sum to the round modulo ring, with no repeated pairs.
        const int center = (*round + (*round & 1) * ring) / 2;
        const int left = pair ? 1 + (center + pair) % ring : 0;
        const int right = 1 + (center + ring - pair) % ring;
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
        *b.order = 0;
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

// Near a gapped solution only the occupied projector is needed. Use the
// pairing buffers for [I -T^t; T I] and its image under A = C^t F C.
// Leave A and the old basis intact until the residual passes.
__global__ void seed_rotation(BlockJacobi b, int n, int occ) {
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage temp;
    int j = blockIdx.x;
    double radius = 0.;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        double a = b.a[i + j * b.size];
        if (i != j)
            radius += fabs(a);
        double gap = b.a[j * (b.size + 1)] - b.a[i * (b.size + 1)];
        b.packed[i + j * n] = (i < occ) != (j < occ) && fabs(gap) >= 1.
                                  ? a / gap
                                  : double(i == j);
    }
    radius = Reduce(temp).Sum(radius);
    if (!threadIdx.x) {
        // Separated Gershgorin intervals certify the occupied cluster.
        double mid =
            .5 * (b.a[(occ - 1) * (b.size + 1)] + b.a[occ * (b.size + 1)]);
        double d = b.a[j * (b.size + 1)] - mid;
        if (!(radius <= 1.e-4 && (j < occ ? -d : d) >= .5))
            atomicExch(b.order, 1);
    }
}

// For Y = A [I; T], solve Y_v - T Y_o = 0 by diagonal preconditioning.
__global__ void refine_rotation(BlockJacobi b, int n, int occ, bool check) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + occ, j = blockIdx.y;
    if (i >= n || (!check && *b.order))
        return;
    double r = b.product[i + j * n];
    if (check) {
        if (!(fabs(r) <= 1.e-15))
            atomicExch(b.order, 1);
        return;
    }
    double t = b.packed[i + j * n]
               + r / (b.a[j * (b.size + 1)] - b.a[i * (b.size + 1)]);
    b.packed[i + j * n] = t;
    b.packed[j + i * n] = -t;
}

__global__ void accept_rotation(BlockJacobi b, int n, const NddoMetrics* m,
                                cudaGraphConditionalHandle loop) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
    if (i >= n || *b.order || m->eigen_info)
        return;
    b.vectors[i + j * b.size] = b.product[i + j * n];
    if (!i && !j) {
        *b.round = -1;
        cudaGraphSetConditional(loop, 0);
    }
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
    if (*b.round < 0) {
        // The response uses Rayleigh diagonals, as in CPU pseudo-diagonalization.
        if (!threadIdx.x && j < n) {
            values[j] = level;
            b.order[j] = j;
        }
        return;
    }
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
    std::size_t total = 0;
    if (n <= capture_limit) {
        check_solver(cusolverDnCreateParams(&solver_params));
        std::size_t host_bytes = 0;
        check_solver(cusolverDnXsyevBatched_bufferSize(
            solver, solver_params, CUSOLVER_EIG_MODE_VECTOR,
            CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, c, n, CUDA_R_64F,
            eigenvalues, CUDA_R_64F, &eigen_bytes, &host_bytes, 1));
        total = eigen_bytes;
        if (host_bytes)
            throw std::runtime_error(
                "CUDA NDDO requires a device-only eigensolver");
    } else {
        // A pivot fits the small-matrix Jacobi solver. Keep its columns
        // sorted so the lower block receives the lower half of the spectrum.
        static_assert(width <= 32);
        const int batches = (n + width - 1) / width;
        check_solver(cusolverDnCreateSyevjInfo(&pivot_params));
        check_solver(cusolverDnXsyevjSetSortEig(pivot_params, 1));
        int work_size = 0;
        check_solver(cusolverDnDsyevjBatched_bufferSize(
            solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, width, c,
            width, eigenvalues, &work_size, pivot_params, batches));
        eigen_bytes = sizeof(double) * work_size;
        total =
            BlockJacobi::blas_offset(n, eigen_bytes) + BlockJacobi::blas_bytes;
        cudaStream_t stream;
        check_blas(cublasGetStream(blas, &stream));
        initialize_basis<<<dim3(grid_size(n), n), kDefaultBlock, 0, stream>>>(
            n, c);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    if (total)
        ATV_CUDA_CHECK(device_malloc(&eigen_work, total));
}

void NddoWorkspace::diagonalize_restricted(cudaStream_t stream) {
    if (n <= capture_limit) {
        ATV_CUDA_CHECK(cudaMemcpyAsync(c, f, sizeof(double) * n * n,
                                       cudaMemcpyDeviceToDevice, stream));
        check_solver(cusolverDnXsyevBatched(
            solver, solver_params, CUSOLVER_EIG_MODE_VECTOR,
            CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, c, n, CUDA_R_64F,
            eigenvalues, CUDA_R_64F, eigen_work, eigen_bytes, nullptr, 0,
            &metrics->eigen_info, 1));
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
    if (occupied > 0 && occupied < n) {
        seed_rotation<<<n, kDefaultBlock, 0, stream>>>(b, n, occupied);
        const int nv = n - occupied;
        const double minus = -1;
        for (int pass = 0; pass < 3; ++pass) {
            check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, occupied,
                                   n, &one, b.a, b.size, b.packed, n, &zero,
                                   b.product, n));
            check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, nv, occupied,
                                   occupied, &minus, b.packed + occupied, n,
                                   b.product, n, &one, b.product + occupied,
                                   n));
            refine_rotation<<<dim3(grid_size(nv), occupied), kDefaultBlock, 0,
                              stream>>>(b, n, occupied, pass == 2);
        }
        check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, c,
                               n, b.packed, n, &zero, b.product, n));
        accept_rotation<<<dim3(grid_size(n), n), kDefaultBlock, 0, stream>>>(
            b, n, metrics, inner);
    }
    const cudaGraphNode_t* tails = nullptr;
    std::size_t count = 0;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr,
                                            &tails, nullptr, &count));
    // The device verdict is the single stream tail. Save it before ending capture.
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
    check_solver(cusolverDnDsyevjBatched(
        solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, width,
        b.pivots, width, b.levels, eigen_work,
        static_cast<int>(eigen_bytes / sizeof(double)), b.info, pivot_params,
        batches));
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
    // Graph execution has one intervention point, after the physical check.
    const int check = slot_of(ATV::nddo::Phase::check);
    for (const auto& slot : plan.slots)
        if (slot.ops.size() > 1
            && (slot.ops.front().component != &stages[check]))
            throw std::invalid_argument(
                "CUDA NDDO components must follow the Check stage");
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
    if (checks) {
        observed_frame = frame;
        observers = plan.slots[slot_of(ATV::nddo::Phase::check)].ops;
    }
    policies.clear();
    if (criteria.empty() || criteria.front() != &criterion)
        throw std::logic_error("CUDA NDDO requires its SCF criterion");
    for (std::size_t i = 1; i < criteria.size(); ++i) {
        auto policy = criteria[i]->device_policy();
        if (!policy)
            throw std::invalid_argument("CUDA NDDO criterion "
                                        + criteria[i]->name()
                                        + " requires a device_policy()");
        policies.push_back(
            {std::move(policy), criteria[i]->contributes_to_convergence()});
    }
    capture(frame, stream);
}

void NddoWorkspace::capture(const cuda::Frame& frame, cudaStream_t stream) {
    if (graph && x == frame.atoms.x && y == frame.atoms.y && z == frame.atoms.z)
        return;
    invalidate_graph();
    // cublasSetStream resets the workspace on every build. Supply the
    // Gram product scratch after that reset and before entering capture.
    if (n > capture_limit)
        check_blas(cublasSetWorkspace(
            blas,
            eigen_work
                + BlockJacobi::blas_offset(n, eigen_bytes) / sizeof(double),
            BlockJacobi::blas_bytes));
    auto capture_loop = [&](cudaGraphExec_t& executable, bool response) {
        cudaGraph_t definition = nullptr;
        ATV_CUDA_CHECK(cudaGraphCreate(&definition, 0));
        try {
            cudaGraphNode_t tail = nullptr;
            auto append = [&](auto kind, auto body) {
                cudaGraphConditionalHandle loop;
                ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
                    &loop, definition, 0, cudaGraphCondAssignDefault));
                cudaKernelNodeParams gate{};
                gate.func = reinterpret_cast<void*>(enter_iteration);
                gate.gridDim = gate.blockDim = dim3(1);
                void* args[] = {&metrics, &loop, &response};
                gate.kernelParams = args;
                cudaGraphNode_t entry;
                ATV_CUDA_CHECK(cudaGraphAddKernelNode(&entry, definition,
                                                      tail ? &tail : nullptr,
                                                      tail ? 1 : 0, &gate));
                cudaGraphNodeParams params{};
                params.type = cudaGraphNodeTypeConditional;
                params.conditional.handle = loop;
                params.conditional.type = kind;
                params.conditional.size = 1;
                ATV_CUDA_CHECK(cudaGraphAddNode(&tail, definition, &entry,
                                                nullptr, 1, &params));
                ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
                    stream, params.conditional.phGraph_out[0], nullptr, nullptr,
                    0, cudaStreamCaptureModeThreadLocal));
                cudaGraph_t captured = nullptr;
                try {
                    body(loop);
                } catch (...) {
                    cudaStreamEndCapture(stream, &captured);
                    throw;
                }
                ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
            };
            if (!response) {
                append(cudaGraphCondTypeWhile, [&](auto loop) {
                    if (n > capture_limit) {
                        // Only the large block Jacobi path needs acceleration.
                        // Its temporary matrices are idle until diagonalization.
                        auto* storage =
                            eigen_work + eigen_bytes / sizeof(double);
                        BlockJacobi b(n, storage);
                        auto* errors =
                            storage
                            + BlockJacobi::bytes(b.size) / sizeof(double);
                        const int nn = n * n;
                        auto* focks = errors + std::size_t(history) * nn;
                        const double one = 1, zero = 0;
                        check_blas(cublasDsymm(
                            blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, n,
                            n, &one, f, n, p, n, &zero, b.a, n));
                        record_commutator<<<grid_size(nn), kDefaultBlock, 0,
                                            stream>>>(n, metrics, b.a, f,
                                                      errors, focks);
                        check_blas(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                               history, history, nn, &one,
                                               errors, nn, errors, nn, &zero,
                                               b.a, history));
                        pulay_weights<<<1, 1, 0, stream>>>(metrics, b.a,
                                                           b.levels);
                        ATV_CUDA_CHECK(cudaGetLastError());
                        check_blas(cublasDgemv(blas, CUBLAS_OP_N, nn, history,
                                               &one, focks, nn, b.levels, 1,
                                               &zero, f, 1));
                    }
                    diagonalize(stream);
                    density(stream);
                    fock(frame, stream);
                    check(stream);
                    decide<<<1, 1, 0, stream>>>(metrics, device_checks, loop);
                    ATV_CUDA_CHECK(cudaGetLastError());
                });
            } else {
                if (occupied < n)
                    append(cudaGraphCondTypeWhile,
                           [&](auto loop) { rotate(frame, stream, loop); });
                // Admit analytic forces only after a successful SCF and response.
                append(cudaGraphCondTypeIf, [&](auto) {
                    pair_forces(n_atoms, n, atoms,
                                reinterpret_cast<const double*>(frame.atoms.x),
                                reinterpret_cast<const double*>(frame.atoms.y),
                                reinterpret_cast<const double*>(frame.atoms.z),
                                occupied < n ? force_p : p, forces,
                                &metrics->pair_error, stream);
                });
            }
            ATV_CUDA_CHECK(cudaGraphInstantiate(&executable, definition, 0));
        } catch (...) {
            cudaGraphDestroy(definition);
            throw;
        }
        cudaGraphDestroy(definition);
    };
    try {
        capture_loop(graph, false);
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
// the entire next iteration off on a terminal vote.
void NddoWorkspace::launch(cuda::Context& ctx, cuda::Frame& frame, int cap) {
    if (!graph || n_atoms != frame.n_atoms() || x != frame.atoms.x
        || y != frame.atoms.y || z != frame.atoms.z
        || (checks && cap > check_capacity))
        throw std::logic_error(
            "Rebuild CUDA NDDO after changing storage or observer capacity");
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    prepare(frame, stream, cap);
    if (policies.empty()) {
        ATV_CUDA_CHECK(cudaGraphLaunch(graph, stream));
    } else {
        // Sequence numbers keep callbacks from a previous nested solve
        // outside this solve's window, even when it exhausted its budget.
        const auto begin = submitted;
        for (int step = 0; step < cap; ++step) {
            {
                std::unique_lock lock(mutex);
                completed.wait(lock, [&] { return submitted - retired < 2; });
                if (terminal > begin)
                    break;
            }
            ATV_CUDA_CHECK(cudaGraphLaunch(graph, stream));
            for (std::size_t i = 0; i < policies.size(); ++i) {
                const auto& policy = policies[i];
                policy.enqueue(&metrics->values, step, &metrics->enabled,
                               &metrics->vote, ctx.stream);
                add_vote<<<1, 1, 0, stream>>>(metrics, i + 1, policy.required,
                                              i + 1 == policies.size());
                ATV_CUDA_CHECK(cudaGetLastError());
            }
            if (ctx.profile)
                ctx.profile->count(Metric::bytes_d2h, sizeof(int));
            ATV_CUDA_CHECK(cudaMemcpyAsync(&host_metrics->enabled,
                                           &metrics->enabled, sizeof(int),
                                           cudaMemcpyDeviceToHost, stream));
            ATV_CUDA_CHECK(cudaLaunchHostFunc(
                stream,
                [](void* data) {
                    auto& w = *static_cast<NddoWorkspace*>(data);
                    std::lock_guard lock(w.mutex);
                    ++w.retired;
                    if (!w.host_metrics->enabled)
                        w.terminal = w.retired;
                    w.completed.notify_one();
                },
                this));
            ++submitted;
        }
    }
    if (!checks)
        return;
    // One stream-ordered delivery per solve. Subsequent solves cannot reuse
    // the mapped records until this callback returns. Never borrow the
    // parent's mutable loop state or make CUDA calls from the callback.
    ATV_CUDA_CHECK(cudaMemcpyAsync(&host_metrics->iterations,
                                   &metrics->iterations, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
    if (ctx.profile)
        ctx.profile->count(Metric::bytes_d2h, sizeof(int));
    ATV_CUDA_CHECK(cudaLaunchHostFunc(
        stream,
        [](void* data) {
            auto& w = *static_cast<NddoWorkspace*>(data);
            if (w.observer_error)
                return;
            try {
                cuda::Context context{};
                IterationStatus status;
                ConvergenceMetrics values;
                context.loop.status = &status;
                context.loop.metrics = &values;
                for (int step = 0; step < w.host_metrics->iterations; ++step) {
                    values = {};
                    for (const auto& op : w.observers) {
                        if (op.frequency
                            && step % op.frequency != op.frequency_phase)
                            continue;
                        op.component->launch({context, w.observed_frame,
                                              slot_of(ATV::nddo::Phase::check),
                                              step});
                        if (status.stop_requested)
                            throw std::logic_error(
                                "CUDA NDDO Check observations are passive. "
                                "Register a Criterion with device_policy() to "
                                "stop SCF");
                    }
                }
            } catch (...) {
                w.observer_error = std::current_exception();
            }
        },
        this));
}
} // namespace ATV::cuda::semiempirical::internal
