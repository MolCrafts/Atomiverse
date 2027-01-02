/// @file cuda/semiempirical/nddo_graph.cu
/// @brief Capture one physical NDDO iteration for device-controlled replay.
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_forces.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include "nddo_ion.cuh"
#include "nddo_orbitals.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ATV::cuda::semiempirical::internal
{
namespace
{
__global__ void decide(NddoMetrics* m, NddoMetrics* checks, cudaGraphConditionalHandle loop)
{
    cudaGraphSetConditional(loop, static_cast<unsigned int>(vote_iteration(*m, checks)));
}

__global__ void enter_iteration(NddoMetrics* m, cudaGraphConditionalHandle loop, bool response)
{
    if (!response && (m->core_error || m->pair_error))
    {
        m->enabled = 0;
        m->verdict = Verdict::Stop;
        m->decision.add(0, Verdict::Stop, true);
    }
    cudaGraphSetConditional(loop, response ? static_cast<int>(m->verdict == Verdict::Converged && !m->rotation_error)
                                           : m->enabled);
}

__global__ void add_vote(NddoMetrics* m, std::size_t index, bool required, bool last)
{
    if (!m->enabled)
        return;
    m->decision.add(index, m->vote, required);
    m->verdict = m->decision.result();
    if (last)
    {
        if (m->iterations == m->cap && m->verdict == Verdict::Continue)
        {
            m->decision.add(0, Verdict::Stop, true);
            m->verdict = Verdict::Stop;
        }
        m->enabled = static_cast<int>(m->verdict == Verdict::Continue);
    }
}

// The library solves larger matrices with a wait on the host. rocSOLVER never does.
#ifdef ATV_GPU_HIP
constexpr int capture_limit = INT_MAX;
#else
constexpr int capture_limit = NddoWorkspace::kRefinementLimit;
#endif
bool uses_pulay(const NddoWorkspace& work) { return work.n > capture_limit || work.uses_refinement(); }

constexpr int width = 32; // two equal block columns per Jacobi pivot
constexpr int half_width = width / 2;

constexpr double roundoff = 64. * std::numeric_limits<double>::epsilon();
constexpr int history = 6; // CPU NDDOSolver::extrapolate_fock_

// Newest first, so the Pulay singular-system fallback always selects slot 0.
// Reset on the first physical projector of every solve, including warm starts.
__global__ void record_commutator(int n, const NddoMetrics* metrics, const double* fp, const double* f, double* errors,
                                  double* focks)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t nn = n * n;
    if (k >= nn)
        return;
    const int i = k % n;
    const int j = k / n;
    const double error = fp[k] - fp[j + i * n];
    const double value = f[max(i, j) + min(i, j) * n];
    for (int h = history - 1; h > 0; --h)
    {
        errors[k + h * nn] = metrics->iterations > h ? errors[k + (h - 1) * nn] : error;
        focks[k + h * nn] = metrics->iterations > h ? focks[k + (h - 1) * nn] : value;
    }
    errors[k] = error;
    focks[k] = value;
}

// Split the long FP-PF inner products over the grid. Only the lower
// triangle of the six-vector Gram matrix enters the Pulay solve.
__global__ void commutator_gram(int nn, const NddoMetrics* metrics, const double* errors, double* gram)
{
    const int i = blockIdx.y;
    const int j = blockIdx.z;
    if (j > i || i >= metrics->iterations)
        return;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Reduce::TempStorage tmp;
    const double dot = Reduce(tmp).Sum(k < nn ? errors[k + i * nn] * errors[k + j * nn] : 0.);
    if (!threadIdx.x)
        atomicAdd(gram + i + j * history, dot);
}

// Eliminate c[0] via sum(c) = 1. The remaining Gram matrix is that of
// R_i - R_0, so an unpivoted Cholesky solve suffices for independent
// differences. This constant (at most 5 by 5) system stays in the graph:
// cuSOLVER LU introduces allocation nodes forbidden in conditional bodies.
__global__ void pulay_weights(const NddoMetrics* metrics, const double* gram, double* weights)
{
    const int count = min(history, metrics->iterations);
    const int i = threadIdx.x;
    weights[i] = static_cast<double>(i == 0);
    __shared__ double l[history][history];
    __shared__ double x[history];
    // One lane per history vector, updating the trailing rows together.
    double rhs = gram[0] - gram[i];
    for (int j = 1; j < count; ++j)
    {
        double v = gram[i + j * history] - gram[i] - gram[j] + gram[0];
        for (int k = 1; k < j; ++k)
        {
            if (i >= j && i < count)
                v -= l[i][k] * l[j][k];
        }
        if (__syncthreads_or(static_cast<int>(i == j && !(v > 1.e-14 * (gram[i + i * history] + gram[0])))))
            return;
        if (i == j)
        {
            l[j][j] = sqrt(v);
            x[j] = rhs / l[j][j];
        }
        __syncthreads();
        if (i > j && i < count)
        {
            l[i][j] = v / l[j][j];
            rhs -= l[i][j] * x[j];
        }
        __syncthreads();
    }
    for (int j = count - 1; j > 0; --j)
    {
        if (i == j)
        {
            for (int k = j + 1; k < count; ++k)
                x[j] -= l[k][j] * x[k];
            x[j] /= l[j][j];
        }
        __syncthreads();
    }
    if (__syncthreads_or(static_cast<int>(i > 0 && i < count && !isfinite(x[i]))))
        return;
    if (i == 0)
    {
        for (int j = 1; j < count; ++j)
            weights[0] -= x[j];
    }
    else if (i < count)
    {
        weights[i] = x[i];
    }
}

struct BlockJacobi
{
    int size;
    double *a, *vectors, *packed, *product, *pivots, *levels;
    int *info, *round, *more, *order;

    BlockJacobi(int n, double* storage)
        : size(((n + width - 1) / width) * width), a(storage), vectors(a + square(size)),
          packed(vectors + square(size)), product(packed + 2 * square(size)), pivots(product + 2 * square(size)),
          levels(pivots + width * size), info(reinterpret_cast<int*>(levels + size)), round(info + size / width),
          more(round + 1), order(more + 1)
    {
    }
    static std::size_t square(std::size_t size) { return size * size; }
    static std::size_t bytes(std::size_t size)
    {
        return (6 * size * size + (width + 1) * size) * sizeof(double) +
               ((size / width + 3 + size) / 2) * sizeof(double);
    }

    static constexpr std::size_t blas_bytes = 4 * 1024 * 1024;
    static std::size_t blas_offset(const NddoWorkspace& work)
    {
        const int n = work.n;
        const auto size = ((n + width - 1) / width) * width;
        // Save the physical Fock matrix during force response. The Pulay
        // and Jacobi buffers are idle then, so reuse them when available.
        const auto end = uses_pulay(work) ? work.eigen_bytes + bytes(size) + 2 * history * sizeof(double) * n * n
                                          : sizeof(double) * n * n;
        return (end + 255) / 256 * 256;
    }

    // Round robin with block zero fixed. Keep the smaller eigenvalues
    // in the lower numbered block regardless of the current pairing.
    __device__ int index(int k) const
    {
        const int ring = 2 * size / width - 1;
        const int pair = k / width;
        // Visit consecutive anti-diagonals. The ring has odd length, so
        // adding it to an odd round allows exact division by two. The ring
        // indices sum to the round modulo ring, with no repeated pairs.
        const int center = (*round + (*round & 1) * ring) / 2;
        const int left = pair ? 1 + (center + pair) % ring : 0;
        const int right = 1 + (center + ring - pair) % ring;
        return (k % width < half_width ? min(left, right) : max(left, right)) * half_width + k % half_width;
    }
};

// A fixed large padding value degrades the absolute accuracy of the
// physical eigenvalues in a mixed pivot. Bound the spectrum by ||F||_inf.
__global__ void padding_bound(int n, const double* f, double* bound)
{
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Reduce::TempStorage temp;
    const int j = blockIdx.x;
    double sum = 0.;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        sum += fabs(f[max(i, j) + n * min(i, j)]);
    sum = Reduce(temp).Sum(sum);
    if (!threadIdx.x && isfinite(sum))
        atomic_max_nonneg(bound, sum);
}

__global__ void initialize_basis(int n, double* c)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i < n)
        c[i + j * n] = static_cast<double>(i == j);
}

__global__ void start_jacobi(BlockJacobi b, int n, const double* c, NddoMetrics* metrics,
                             cudaGraphConditionalHandle loop)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i >= b.size)
        return;
    if (!i && !j)
    {
        *b.round = 0;
        *b.order = 0;
        *b.more = 0;
        cudaGraphSetConditional(loop, 1);
    }
    const auto k = i + static_cast<std::size_t>(j) * b.size;
    const double value = i < n && j < n ? b.packed[max(i, j) + n * min(i, j)] : (i == j ? 2. * b.levels[0] + 1. : 0.);
    if (!isfinite(value))
        atomicExch(&metrics->eigen_info, 1);
    b.a[k] = isfinite(value) ? value : 0.;
    b.vectors[k] = i < n && j < n ? c[i + n * j] : static_cast<double>(i == j);
}

// Near a gapped solution only the occupied projector is needed. Use the
// pairing buffers for [I -T^t; T I] and its image under A = C^t F C.
// Leave A and the old basis intact until the residual passes.
template <bool Refine>
__global__ void seed_rotation(BlockJacobi b, int n, int occ)
{
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Reduce::TempStorage temp;
    int j = blockIdx.x;
    double radius = 0.;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        double a = b.a[i + j * b.size];
        if (i != j)
            radius += fabs(a);
        double gap = b.a[j * (b.size + 1)] - b.a[i * (b.size + 1)];
        b.packed[i + j * n] = (i < occ) != (j < occ) && fabs(gap) >= 1. ? a / gap : static_cast<double>(i == j);
    }
    radius = Reduce(temp).Sum(radius);
    if (!threadIdx.x)
    {
        // Separated Gershgorin intervals certify the occupied cluster.
        double mid = .5 * (b.a[(occ - 1) * (b.size + 1)] + b.a[occ * (b.size + 1)]);
        double d = b.a[j * (b.size + 1)] - mid;
        if constexpr (Refine)
        {
            b.levels[j] = static_cast<double>(!((j < occ ? -d : d) >= radius + .25));
        }
        else if (!(radius <= 1.e-4 && (j < occ ? -d : d) >= .5))
        {
            atomicExch(b.order, 1);
        }
    }
}

__device__ void correct_amplitude(BlockJacobi b, int n, int i, int j, double r)
{
    double t = b.packed[i + j * n] + r / (b.a[j * (b.size + 1)] - b.a[i * (b.size + 1)]);
    b.packed[i + j * n] = t;
    b.packed[j + i * n] = -t;
}

// For Y = A [I; T], solve Y_v - T Y_o = 0 by diagonal preconditioning.
__global__ void refine_rotation(BlockJacobi b, int n, int occ, bool check)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + occ;
    int j = blockIdx.y;
    if (i >= n || (!check && *b.order))
        return;
    double r = b.product[i + j * n];
    if (check)
    {
        if (!(fabs(r) <= 1.e-15))
            atomicExch(b.order, 1);
        return;
    }
    correct_amplitude(b, n, i, j, r);
}

__global__ void accept_rotation(BlockJacobi b, int n, const NddoMetrics* m, cudaGraphConditionalHandle loop)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i >= n || *b.order || m->eigen_info)
        return;
    b.vectors[i + j * b.size] = b.product[i + j * n];
    if (!i && !j)
    {
        *b.round = -1;
        cudaGraphSetConditional(loop, 0);
    }
}

__global__ void pack_pairs(BlockJacobi b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i >= b.size)
        return;
    int row = b.index(i);
    int col = b.index(j);
    const auto k = i + static_cast<std::size_t>(j) * 2 * b.size;
    double x = b.a[row + static_cast<std::size_t>(col) * b.size];
    b.packed[k] = x;
    b.packed[k + b.size] = b.vectors[i + static_cast<std::size_t>(col) * b.size];
    if (i / width == j / width)
        b.pivots[i % width + j * width] = x;
}

__global__ void unpack_pairs(BlockJacobi b, NddoMetrics* m)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    bool more = false;
    if (i < b.size)
    {
        int row = b.index(i);
        int col = b.index(j);
        const auto k = i + static_cast<std::size_t>(j) * 2 * b.size;
        // The solved pivot is diagonal. Avoid reintroducing roundoff
        // from multiplying it by both rotations.
        const double x = i / width == j / width ? (i == j ? b.levels[i] : 0.) : b.packed[k];
        b.a[row + static_cast<std::size_t>(col) * b.size] = x;
        b.vectors[i + static_cast<std::size_t>(col) * b.size] = b.product[k + b.size];
        if (!isfinite(x) || (i == j && b.info[i / width]))
            atomicExch(&m->eigen_info, 1);
        more = i != j && fabs(x) > 1.e-15;
    }
    if (__syncthreads_or(static_cast<int>(more)) && !threadIdx.x)
        atomicExch(b.more, 1);
}

__global__ void repeat_jacobi(BlockJacobi b, NddoMetrics* m, cudaGraphConditionalHandle loop)
{
    ++*b.round;
    if (*b.more && *b.round >= 32 * (2 * b.size / width - 1))
        m->eigen_info = 1;
    cudaGraphSetConditional(loop, static_cast<unsigned int>(*b.more != 0 && m->eigen_info == 0));
    *b.more = 0;
}

// Rank the diagonal with original column as a tie break. O(N²), like
// the final gather. All padded columns lie above the molecular spectrum.
__global__ void rank_levels(BlockJacobi b, double* values, int n, const NddoMetrics* metrics)
{
    if (metrics->eigen_info)
        return;
    using Reduce = cub::BlockReduce<int, kDefaultBlock>;
    __shared__ Reduce::TempStorage temp;
    int j = blockIdx.x;
    double level = b.a[static_cast<std::size_t>(j) * (b.size + 1)];
    if (*b.round < 0)
    {
        // The response uses Rayleigh diagonals, as in CPU pseudo-diagonalization.
        if (!threadIdx.x && j < n)
        {
            values[j] = level;
            b.order[j] = j;
        }
        return;
    }
    int rank = 0;
    for (int i = threadIdx.x; i < b.size; i += blockDim.x)
    {
        double x = b.a[static_cast<std::size_t>(i) * (b.size + 1)];
        rank += static_cast<int>(x < level || (x == level && i < j));
    }
    rank = Reduce(temp).Sum(rank);
    if (!threadIdx.x && rank < n)
    {
        values[rank] = level;
        b.order[rank] = j;
    }
}

__global__ void gather_vectors(BlockJacobi b, int n, double* c, const NddoMetrics* m)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i < n)
    {
        c[i + j * n] =
            m->eigen_info ? static_cast<double>(i == j) : b.vectors[i + static_cast<std::size_t>(b.order[j]) * b.size];
    }
}

// The capture already owns the stream of both libraries. Suspend it at
// the device gate and resume on the same stream inside the selected body.
cudaGraphNode_t begin_branch(cudaStream_t stream, cudaGraph_t body, cudaGraphConditionalHandle handle,
                             cudaGraphConditionalNodeType type)
{
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* tails = nullptr;
    std::size_t count = 0;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &tails, nullptr, &count));
    if (count != 1)
        throw std::logic_error("Unexpected NDDO solver capture dependencies");
    auto* const dependency = tails[0];
    cudaGraph_t captured = nullptr;
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
    cudaGraphNodeParams branch{};
    branch.type = cudaGraphNodeTypeConditional;
    branch.conditional.type = type;
    branch.conditional.handle = handle;
    branch.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    ATV_CUDA_CHECK(cudaGraphAddNode(&node, body, &dependency, nullptr, count, &branch));
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, branch.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                                 cudaStreamCaptureModeThreadLocal));
    return node;
}

void end_branch(cudaStream_t stream, cudaGraph_t body, cudaGraphNode_t node)
{
    cudaGraph_t captured = nullptr;
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, body, &node, nullptr, 1, cudaStreamCaptureModeThreadLocal));
}

// Polar Newton step X <- X (3I - X^t X) / 2. Correct the full basis,
// including the overlap between occupied and virtual columns.
void polar_step(cublasHandle_t blas, int n, double* c, BlockJacobi b, cudaStream_t stream)
{
    const double one = 1.;
    const double zero = 0.;
    transform_orbitals(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, c, n, c, n, &zero, b.a, n);
    ATV_CUDA_CHECK(cudaMemcpyAsync(b.vectors, c, sizeof(double) * n * n, cudaMemcpyDeviceToDevice, stream));
    const double minus_half = -0.5;
    const double three_halves = 1.5;
    transform_orbitals(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &minus_half, b.vectors, n, b.a, n, &three_halves, c, n);
}

void rotation_residual(cublasHandle_t blas, BlockJacobi b, int n, int occ)
{
    const double one = 1.;
    const double zero = 0.;
    const double minus = -1.;
    const int nv = n - occ;
    transform_orbitals(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, occ, n, &one, b.a, b.size, b.packed, n, &zero, b.product, n);
    transform_orbitals(blas, CUBLAS_OP_N, CUBLAS_OP_N, nv, occ, occ, &minus, b.packed + occ, n, b.product, n, &one,
                       b.product + occ, n);
}

// The columns of A = C^t F C must lie in disjoint occupied and virtual
// Gershgorin intervals with at least 0.5 eV between the two sets.
__global__ void start_refinement(BlockJacobi b, int n, const NddoMetrics* m, cudaGraphConditionalHandle loop)
{
    bool invalid = !m->basis_ready;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        invalid |= b.levels[j] != 0.;
    const int fallback = __syncthreads_or(static_cast<int>(invalid));
    if (!threadIdx.x)
    {
        *b.round = 0;
        *b.order = fallback;
        cudaGraphSetConditional(loop, static_cast<unsigned>(fallback == 0));
    }
}

__global__ void update_rotation(BlockJacobi b, int n, int occ)
{
    const int j = blockIdx.x;
    bool more = false;
    for (int i = threadIdx.x + occ; i < n; i += blockDim.x)
    {
        const double r = b.product[i + j * n];
        more |= !(fabs(r) <= 1.e-14);
        correct_amplitude(b, n, i, j, r);
    }
    const int retry = __syncthreads_or(static_cast<int>(more));
    if (!threadIdx.x)
        b.levels[j] = retry;
}

__global__ void repeat_refinement(BlockJacobi b, int occ, NddoMetrics* m, cudaGraphConditionalHandle loop)
{
    bool more = false;
    for (int j = threadIdx.x; j < occ; j += blockDim.x)
        more |= b.levels[j] != 0.;
    const int retry = __syncthreads_or(static_cast<int>(more));
    if (!threadIdx.x)
    {
        ++m->refinement_steps;
        // A slowly contracting or divergent iteration costs more than a
        // restart. The budget here never replaces either SCF criterion.
        *b.order = static_cast<int>(++*b.round >= 12 && retry != 0);
        cudaGraphSetConditional(loop, static_cast<unsigned>(retry != 0 && *b.order == 0));
    }
}

// Test the actual rotated orbitals, independently of the linearized
// correction. Retain their Rayleigh energies for force response.
__global__ void verify_rotation(BlockJacobi b, int n, int occ, double* energies)
{
    const int j = blockIdx.x;
    const double energy = b.a[j * (b.size + 1)];
    bool invalid = !isfinite(energy);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        const double overlap = b.packed[i + j * n] - static_cast<double>(i == j);
        invalid |= !(fabs(overlap) <= roundoff);
        if (i >= occ && j < occ)
            invalid |= !(fabs(b.a[i + j * b.size]) <= roundoff * fmax(1., fabs(energy)));
    }
    const int failed = __syncthreads_or(static_cast<int>(invalid));
    if (!threadIdx.x)
    {
        b.levels[j] = failed;
        energies[j] = energy;
    }
}

__global__ void select_full_solve(BlockJacobi b, int n, NddoMetrics* m, cudaGraphConditionalHandle solve)
{
    bool failed = *b.order != 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        failed |= b.levels[j] != 0.;
    const int fallback = __syncthreads_or(static_cast<int>(failed));
    if (!threadIdx.x)
    {
        m->full_solves += fallback;
        m->basis_ready = true;
        cudaGraphSetConditional(solve, static_cast<unsigned>(fallback));
    }
}
} // namespace

void NddoWorkspace::refine_basis(cudaStream_t stream)
{
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t body = nullptr;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &body));
    cudaGraphConditionalHandle loop = 0;
    cudaGraphConditionalHandle solve = 0;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&loop, body, 0, cudaGraphCondAssignDefault));
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&solve, body, 0, cudaGraphCondAssignDefault));

    BlockJacobi b(n, eigen_work);
    const double one = 1.;
    const double zero = 0.;
    auto transform = [&] {
        check_blas(
            cublasDsymm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, n, n, &one, f, n, c, n, &zero, b.product, n));
        transform_orbitals(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, c, n, b.product, n, &zero, b.a, b.size);
    };
    transform();
    seed_rotation<true><<<n, kDefaultBlock, 0, stream>>>(b, n, occupied);
    start_refinement<<<1, kDefaultBlock, 0, stream>>>(b, n, metrics, loop);
    ATV_CUDA_CHECK(cudaGetLastError());
    auto* node = begin_branch(stream, body, loop, cudaGraphCondTypeWhile);
    rotation_residual(blas, b, n, occupied);
    update_rotation<<<occupied, kDefaultBlock, 0, stream>>>(b, n, occupied);
    repeat_refinement<<<1, kDefaultBlock, 0, stream>>>(b, occupied, metrics, loop);
    ATV_CUDA_CHECK(cudaGetLastError());
    end_branch(stream, body, node);

    // The unnormalized rotation has a quadratic Gram error. Two polar
    // steps reduce it to eighth order in the occupied-virtual coupling.
    transform_orbitals(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, c, n, b.packed, n, &zero, b.product, n);
    ATV_CUDA_CHECK(cudaMemcpyAsync(c, b.product, sizeof(double) * n * n, cudaMemcpyDeviceToDevice, stream));
    polar_step(blas, n, c, b, stream);
    polar_step(blas, n, c, b, stream);
    transform();
    transform_orbitals(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, c, n, c, n, &zero, b.packed, n);
    verify_rotation<<<n, kDefaultBlock, 0, stream>>>(b, n, occupied, eigenvalues);
    select_full_solve<<<1, kDefaultBlock, 0, stream>>>(b, n, metrics, solve);
    ATV_CUDA_CHECK(cudaGetLastError());
    node = begin_branch(stream, body, solve, cudaGraphCondTypeIf);
    ATV_CUDA_CHECK(cudaMemcpyAsync(c, f, sizeof(double) * n * n, cudaMemcpyDeviceToDevice, stream));
    batched->launch(solver, n, c, eigenvalues, &metrics->eigen_info, stream);
    end_branch(stream, body, node);
}

IonSystem NddoWorkspace::ion_system(double* mixed)
{
    // Only large matrices need this scratch during the SCF.
    auto* const coupling = eigen_work;
    return {n,
            n_atoms,
            occupied,
            rows.view(),
            atoms,
            pair_tiles,
            h,
            p,
            f,
            c,
            mixed,
            next,
            coupling,
            coupling + static_cast<std::size_t>(n) * n,
            reinterpret_cast<PulayHistory*>(spin_history),
            static_cast<IonExchange*>(scratch),
            metrics,
            device_checks};
}

// One kernel runs the iterations. It leaves only to converge, to stop, for an
// outside policy, or for a Fock matrix without a gap.
void NddoWorkspace::iterate_ion(cudaStream_t stream, cudaGraphConditionalHandle loop)
{
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t body = nullptr;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &body));
    cudaGraphConditionalHandle retry = 0;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&retry, body, 0, cudaGraphCondAssignDefault));
    launch_ion_scf(ion_system(force_p), stream, loop, retry);
    auto* const node = begin_branch(stream, body, retry, cudaGraphCondTypeIf);
    ATV_CUDA_CHECK(cudaMemcpyAsync(c, force_p, sizeof(double) * n * n, cudaMemcpyDeviceToDevice, stream));
    batched->launch(solver, n, c, eigenvalues, &metrics->eigen_info, stream);
    end_branch(stream, body, node);
}

namespace
{
template <class To, class From>
__global__ void convert(int count, const From* from, To* to)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count)
        to[k] = static_cast<To>(from[k]);
}
} // namespace

// The eigenvectors of the first Fock matrix, in single precision. A failure
// leaves a basis that the gap test of the SCF kernel rejects.
void NddoWorkspace::start_ion(cudaStream_t stream)
{
    const int nn = n * n;
    auto* const matrix = reinterpret_cast<float*>(next);
    auto* const levels = reinterpret_cast<float*>(eigenvalues);
    convert<<<grid_size(nn), kDefaultBlock, 0, stream>>>(nn, f, matrix);
    ATV_CUDA_CHECK(cudaGetLastError());
    check_solver(cusolverDnSsyevjBatched(solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, matrix, n, levels,
                                         reinterpret_cast<float*>(eigen_work), start_work_size,
                                         reinterpret_cast<int*>(scratch), pivot_params, 1));
    convert<<<grid_size(nn), kDefaultBlock, 0, stream>>>(nn, matrix, c);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void NddoWorkspace::setup_solver()
{
    spectrum_work_size = 0;
    if (ion)
    {
        // A rough basis in single precision starts the refinement. Three
        // sweeps leave couplings well below the gap.
        check_solver(cusolverDnCreateSyevjInfo(&pivot_params));
        check_solver(cusolverDnXsyevjSetSortEig(pivot_params, 1));
        check_solver(cusolverDnXsyevjSetMaxSweeps(pivot_params, 3));
        check_solver(cusolverDnSsyevjBatched_bufferSize(
            solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, reinterpret_cast<float*>(next), n,
            reinterpret_cast<float*>(eigenvalues), &start_work_size, pivot_params, 1));
    }
    if (n <= capture_limit)
    {
        batched->reserve(solver, false, n, 1);
    }
    else
    {
        check_solver(cusolverDnDsyevd_bufferSize(solver, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, f, n,
                                                 eigenvalues, &spectrum_work_size));
        // A pivot fits the small-matrix Jacobi solver. Keep its columns
        // sorted so the lower block receives the lower half of the spectrum.
        static_assert(width <= 32);
        const int batches = (n + width - 1) / width;
        check_solver(cusolverDnCreateSyevjInfo(&pivot_params));
        check_solver(cusolverDnXsyevjSetSortEig(pivot_params, 1));
        int work_size = 0;
        check_solver(cusolverDnDsyevjBatched_bufferSize(solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, width,
                                                        c, width, eigenvalues, &work_size, pivot_params, batches));
        eigen_bytes = sizeof(double) * work_size;
    }
    if (uses_pulay(*this))
    {
        cudaStream_t stream = nullptr;
        check_blas(cublasGetStream(blas, &stream));
        initialize_basis<<<dim3(grid_size(n), n), kDefaultBlock, 0, stream>>>(n, c);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    const auto total = std::max(BlockJacobi::blas_offset(*this) + BlockJacobi::blas_bytes,
                                sizeof(float) * static_cast<std::size_t>(start_work_size));
    ATV_CUDA_CHECK(device_malloc(&eigen_work, total));
}

void NddoWorkspace::diagonalize_restricted(cudaStream_t stream)
{
    if (uses_refinement() && graph_capture::active(stream))
    {
        refine_basis(stream);
        return;
    }
    if (n <= capture_limit)
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(c, f, sizeof(double) * n * n, cudaMemcpyDeviceToDevice, stream));
        batched->launch(solver, n, c, eigenvalues, &metrics->eigen_info, stream);
        return;
    }
    const std::size_t eigen_size = eigen_bytes / sizeof(double);
    BlockJacobi b(n, eigen_work + eigen_size);
    const dim3 grid(grid_size(b.size), b.size);
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t body = nullptr;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &body));
    cudaGraphConditionalHandle inner = 0;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&inner, body, 0, cudaGraphCondAssignDefault));
    ATV_CUDA_CHECK(cudaMemsetAsync(&metrics->eigen_info, 0, sizeof(int), stream));
    if (b.size != n)
    {
        ATV_CUDA_CHECK(cudaMemsetAsync(b.levels, 0, sizeof(double), stream));
        padding_bound<<<n, kDefaultBlock, 0, stream>>>(n, f, b.levels);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    // Start in the previous orthonormal basis. Only the lower triangle of
    // F is defined. Both scratch matrices are free until the first pairing.
    const double one = 1;
    const double zero = 0;
    check_blas(
        cublasDsymm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, n, n, &one, f, n, c, n, &zero, b.product, n));
    check_blas(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, c, n, b.product, n, &zero, b.packed, n));
    start_jacobi<<<grid, kDefaultBlock, 0, stream>>>(b, n, c, metrics, inner);
    if (occupied > 0 && occupied < n)
    {
        seed_rotation<false><<<n, kDefaultBlock, 0, stream>>>(b, n, occupied);
        const int nv = n - occupied;
        for (int pass = 0; pass < 3; ++pass)
        {
            rotation_residual(blas, b, n, occupied);
            refine_rotation<<<dim3(grid_size(nv), occupied), kDefaultBlock, 0, stream>>>(b, n, occupied, pass == 2);
        }
        check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, c, n, b.packed, n, &zero, b.product, n));
        accept_rotation<<<dim3(grid_size(n), n), kDefaultBlock, 0, stream>>>(b, n, metrics, inner);
    }
    auto* const node = begin_branch(stream, body, inner, cudaGraphCondTypeWhile);
    pack_pairs<<<grid, kDefaultBlock, 0, stream>>>(b);
    const int batches = b.size / width;
    check_solver(cusolverDnDsyevjBatched(solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, width, b.pivots,
                                         width, b.levels, eigen_work, static_cast<int>(eigen_bytes / sizeof(double)),
                                         b.info, pivot_params, batches));
    // Right multiply both A and V by the block diagonal rotation.
    // Left multiply only the upper (A) rows by its transpose.
    const int ld = 2 * b.size;
    check_blas(cublasDgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, ld, width, width, &one, b.packed, ld,
                                         ld * width, b.pivots, width, width * width, &zero, b.product, ld, ld * width,
                                         batches));
    check_blas(cublasDgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, b.size, width, &one, b.pivots, width,
                                         width * width, b.product, ld, width, &zero, b.packed, ld, width, batches));
    unpack_pairs<<<grid, kDefaultBlock, 0, stream>>>(b, metrics);
    repeat_jacobi<<<1, 1, 0, stream>>>(b, metrics, inner);
    end_branch(stream, body, node);
    rank_levels<<<b.size, kDefaultBlock, 0, stream>>>(b, eigenvalues, n, metrics);
    gather_vectors<<<dim3(grid_size(n), n), kDefaultBlock, 0, stream>>>(b, n, c, metrics);
    ATV_CUDA_CHECK(cudaGetLastError());
    polar_step(blas, n, c, b, stream);
}

void NddoWorkspace::setup_observers(const Plan<cuda::Component>& plan, int cap)
{
    // Graph execution has one intervention point, after the physical check.
    const int check = slot_of(ATV::nddo::Phase::check);
    for (const auto& slot : plan.slots)
    {
        if (slot.ops.size() > 1 && (slot.ops.front().component != &stages[check]))
            throw std::invalid_argument("CUDA NDDO components must follow the Check stage");
    }
    const bool observed = std::ranges::any_of(plan.slots, [](const auto& slot) { return slot.ops.size() > 1; });
    if (observed ? check_capacity >= cap : !checks)
        return;
    invalidate_graph();
    if (checks)
        ATV_CUDA_CHECK(cudaFreeHost(checks));
    checks = device_checks = nullptr;
    check_capacity = 0;
    if (observed)
    {
        ATV_CUDA_CHECK(cudaHostAlloc(&checks, sizeof(NddoMetrics) * cap, cudaHostAllocMapped));
        ATV_CUDA_CHECK(cudaHostGetDevicePointer(&device_checks, checks, 0));
        check_capacity = cap;
    }
}

void NddoWorkspace::invalidate_graph() noexcept
{
    if (graph)
        cudaGraphExecDestroy(graph);
    graph = nullptr;
    if (response_graph)
        cudaGraphExecDestroy(response_graph);
    response_graph = nullptr;
}

void NddoWorkspace::setup(const cuda::Frame& frame, cudaStream_t stream, const Plan<cuda::Component>& plan, int cap,
                          const std::vector<cuda::Criterion*>& criteria)
{
    setup_observers(plan, cap);
    if (checks)
    {
        observed_frame = frame;
        observers = plan.slots[slot_of(ATV::nddo::Phase::check)].ops;
    }
    policies.clear();
    if (criteria.empty() || criteria.front() != &criterion)
        throw std::logic_error("CUDA NDDO requires its SCF criterion");
    for (std::size_t i = 1; i < criteria.size(); ++i)
    {
        auto policy = criteria[i]->device_policy();
        if (!policy)
            throw std::invalid_argument("CUDA NDDO criterion " + criteria[i]->name() + " requires a device_policy()");
        policies.push_back({std::move(policy), criteria[i]->contributes_to_convergence()});
    }
    capture(frame, stream);
}

void NddoWorkspace::capture(const cuda::Frame& frame, cudaStream_t stream)
{
    if (graph && x == frame.atoms.x && y == frame.atoms.y && z == frame.atoms.z)
        return;
    invalidate_graph();
    // Both density and response GEMMs can require temporary storage.
    // Conditional graphs forbid allocation nodes, so supply scratch after
    // cublasSetStream resets the handle and before capturing either graph.
    const auto offset = BlockJacobi::blas_offset(*this) / sizeof(double);
    check_blas(cublasSetWorkspace(blas, eigen_work + offset, BlockJacobi::blas_bytes));
    auto capture_loop = [&](cudaGraphExec_t& executable, bool response) {
        cudaGraph_t definition = nullptr;
        ATV_CUDA_CHECK(cudaGraphCreate(&definition, 0));
        try
        {
            cudaGraphNode_t tail = nullptr;
            auto append = [&](auto kind, auto body) {
                cudaGraphConditionalHandle loop = 0;
                ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&loop, definition, 0, cudaGraphCondAssignDefault));
                cudaKernelNodeParams gate{};
                gate.func = reinterpret_cast<void*>(enter_iteration);
                gate.gridDim = gate.blockDim = dim3(1);
                void* args[] = {&metrics, &loop, &response};
                gate.kernelParams = args;
                cudaGraphNode_t entry = nullptr;
                ATV_CUDA_CHECK(cudaGraphAddKernelNode(&entry, definition, tail ? &tail : nullptr, tail ? 1 : 0, &gate));
                cudaGraphNodeParams params{};
                params.type = cudaGraphNodeTypeConditional;
                params.conditional.handle = loop;
                params.conditional.type = kind;
                params.conditional.size = 1;
                ATV_CUDA_CHECK(cudaGraphAddNode(&tail, definition, &entry, nullptr, 1, &params));
                ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, params.conditional.phGraph_out[0], nullptr,
                                                             nullptr, 0, cudaStreamCaptureModeThreadLocal));
                cudaGraph_t captured = nullptr;
                try
                {
                    body(loop);
                }
                catch (...)
                {
                    cudaStreamEndCapture(stream, &captured);
                    throw;
                }
                ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
            };
            if (!response)
            {
                append(cudaGraphCondTypeWhile, [&](auto loop) {
                    if (ion)
                    {
                        iterate_ion(stream, loop);
                        return;
                    }
                    if (uses_pulay(*this))
                    {
                        // Extrapolate the next Fock only. The physical Fock
                        // still supplies the energy and force response.
                        // Its temporary matrices are idle until diagonalization.
                        const std::size_t eigen_size = eigen_bytes / sizeof(double);
                        auto* storage = eigen_work + eigen_size;
                        BlockJacobi b(n, storage);
                        const std::size_t jacobi_size = BlockJacobi::bytes(b.size) / sizeof(double);
                        auto* errors = storage + jacobi_size;
                        const int nn = n * n;
                        auto* focks = errors + static_cast<std::size_t>(history) * nn;
                        const double one = 1;
                        const double zero = 0;
                        check_blas(cublasDsymm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, n, n, &one, f, n, p, n,
                                               &zero, b.a, n));
                        record_commutator<<<grid_size(nn), kDefaultBlock, 0, stream>>>(n, metrics, b.a, f, errors,
                                                                                       focks);
                        if (uses_refinement())
                        {
                            ATV_CUDA_CHECK(cudaMemsetAsync(b.a, 0, history * history * sizeof(double), stream));
                            commutator_gram<<<dim3(grid_size(nn), history, history), kDefaultBlock, 0, stream>>>(
                                nn, metrics, errors, b.a);
                        }
                        else
                        {
                            check_blas(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, history, history, nn, &one, errors,
                                                   nn, errors, nn, &zero, b.a, history));
                        }
                        pulay_weights<<<1, history, 0, stream>>>(metrics, b.a, b.levels);
                        ATV_CUDA_CHECK(cudaGetLastError());
                        check_blas(
                            cublasDgemv(blas, CUBLAS_OP_N, nn, history, &one, focks, nn, b.levels, 1, &zero, f, 1));
                    }
                    diagonalize(stream);
                    density(stream);
                    fock(frame, stream);
                    check(stream);
                    decide<<<1, 1, 0, stream>>>(metrics, device_checks, loop);
                    ATV_CUDA_CHECK(cudaGetLastError());
                });
            }
            else
            {
                if (occupied < n && !ion)
                    append(cudaGraphCondTypeWhile, [&](auto loop) { rotate(frame, stream, loop); });
                // Admit analytic forces only after a successful SCF and response.
                append(cudaGraphCondTypeIf, [&](auto) {
                    if (ion)
                        launch_ion_response(ion_system(eigen_work + 2 * static_cast<std::size_t>(n) * n), force_p,
                                            eigenvalues, stream);
                    pair_forces(rows, n, atoms, reinterpret_cast<const double*>(frame.atoms.x),
                                reinterpret_cast<const double*>(frame.atoms.y),
                                reinterpret_cast<const double*>(frame.atoms.z), ion || occupied < n ? force_p : p,
                                forces, &metrics->pair_error, stream);
                });
            }
            ATV_CUDA_CHECK(cudaGraphInstantiate(&executable, definition, 0));
        }
        catch (...)
        {
            cudaGraphDestroy(definition);
            throw;
        }
        cudaGraphDestroy(definition);
    };
    try
    {
        capture_loop(graph, false);
        capture_loop(response_graph, true);
    }
    catch (...)
    {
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
void NddoWorkspace::launch(cuda::Context& ctx, cuda::Frame& frame, int cap)
{
    if (!graph || n_atoms != frame.n_atoms() || x != frame.atoms.x || y != frame.atoms.y || z != frame.atoms.z ||
        (checks && cap > check_capacity))
        throw std::logic_error("Rebuild CUDA NDDO after changing storage or observer capacity");
    auto* stream = static_cast<cudaStream_t>(ctx.stream);
    prepare(frame, ctx, cap);
    if (policies.empty())
    {
        ATV_CUDA_CHECK(cudaGraphLaunch(graph, stream));
    }
    else
    {
        // Sequence numbers keep callbacks from a previous nested solve
        // outside this solve's window, even when it exhausted its budget.
        const auto begin = submitted;
        for (int step = 0; step < cap; ++step)
        {
            {
                std::unique_lock lock(mutex);
                completed.wait(lock, [&] { return submitted - retired < 2; });
                if (terminal > begin)
                    break;
            }
            ATV_CUDA_CHECK(cudaGraphLaunch(graph, stream));
            for (std::size_t i = 0; i < policies.size(); ++i)
            {
                const auto& policy = policies[i];
                policy.enqueue(&metrics->values, step, &metrics->enabled, &metrics->vote, ctx.stream);
                add_vote<<<1, 1, 0, stream>>>(metrics, i + 1, policy.required, i + 1 == policies.size());
                ATV_CUDA_CHECK(cudaGetLastError());
            }
            if (ctx.profile)
                ctx.profile->count(Metric::bytes_d2h, sizeof(int));
            ATV_CUDA_CHECK(cudaMemcpyAsync(&host_metrics->enabled, &metrics->enabled, sizeof(int),
                                           cudaMemcpyDeviceToHost, stream));
            ATV_CUDA_CHECK(cudaLaunchHostFunc(
                stream,
                [](void* data) {
                    auto& w = *static_cast<NddoWorkspace*>(data);
                    std::scoped_lock lock(w.mutex);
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
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(&host_metrics->iterations, &metrics->iterations, sizeof(int), cudaMemcpyDeviceToHost, stream));
    if (ctx.profile)
        ctx.profile->count(Metric::bytes_d2h, sizeof(int));
    ATV_CUDA_CHECK(cudaLaunchHostFunc(
        stream,
        [](void* data) {
            auto& w = *static_cast<NddoWorkspace*>(data);
            if (w.observer_error)
                return;
            try
            {
                cuda::Context context{};
                IterationStatus status;
                ConvergenceMetrics values;
                context.loop.status = &status;
                context.loop.metrics = &values;
                for (int step = 0; step < w.host_metrics->iterations; ++step)
                {
                    values = {};
                    for (const auto& op : w.observers)
                    {
                        if (op.frequency && step % op.frequency != op.frequency_phase)
                            continue;
                        op.component->launch({context, w.observed_frame, slot_of(ATV::nddo::Phase::check), step});
                        if (status.stop_requested)
                            throw std::logic_error("CUDA NDDO Check observations are passive. "
                                                   "Register a Criterion with device_policy() to "
                                                   "stop SCF");
                    }
                }
            }
            catch (...)
            {
                w.observer_error = std::current_exception();
            }
        },
        this));
}
} // namespace ATV::cuda::semiempirical::internal
