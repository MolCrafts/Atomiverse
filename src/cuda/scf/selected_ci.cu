// Selected-CI space enlargement and iterative solution.
#include "atomiverse/core/internal/cleanup.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cpu/scf/internal/selected_ci.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/scf/internal/selected_ci.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/selected_ci.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_radix_sort.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_scan.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_select.cuh>
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>
#include <cmath>

namespace ATV::cuda::scf
{
#if CUDART_VERSION >= 12040
namespace
{
using Mask = internal::Occupation;
constexpr int threads = 128;
constexpr Mask invalid = ~Mask{0};

struct Link
{
    double value;
    int target, pair, sign;
};
struct Spin
{
    Mask* masks;
    int *remap, *singles, *total;
    Link* links;
    double* energy;
};
// NOLINTNEXTLINE(cppcoreguidelines-use-enum-class): the codes go through an integer that the kernels write
enum Failure
{
    success,
    capacity_error,
    empty_space,
    projection_error,
    dependent,
    exhausted
};
struct Control
{
    int count[2], next[2], k, iterations, cycles, actions, info;
    double tolerance, previous, energy, norm, length, last_macro;
    double one, zero, minus;
    bool final, skip_selection, stop;
    Failure failure;
};
struct Space
{
    Control* state;
    int n, occ, cap, size, width;
    long long full;
    Spin spin[2];
    double *h, *g, *maxima, *coeff, *diag, *direction, *image, *basis, *images;
    double *projected, *ritz, *values, *dots;

    __device__ double eri(int i, int j, int a, int b) const { return g[((i * n + j) * n + a) * n + b]; }
    __device__ int active() const { return state->count[0] * state->count[1]; }
};
__device__ int first(Mask s) { return __ffsll(static_cast<long long>(s)) - 1; }

__global__ void initialize(Space d, double start)
{
    auto& c = *d.state;
    c = Control{};
    c.one = 1;
    c.minus = -1;
    c.tolerance = start;
    c.count[0] = c.count[1] = 1;
    d.spin[0].masks[0] = d.spin[1].masks[0] = (Mask{1} << d.occ) - 1;
    d.coeff[0] = 1;
}
__global__ void pair_bounds(Space d)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= d.n * d.n)
        return;
    double f = d.h[p];
    double bound = 0;
    for (int j = 0; j < d.n; ++j)
        f -= 0.5 * d.eri(p / d.n, j, j, p % d.n);
    f /= 2 * d.occ;
    for (int r = 0; r < d.n; ++r)
    {
        for (int s = 0; s < d.n; ++s)
            bound = fmax(bound, 0.5 * fabs(d.eri(p / d.n, p % d.n, r, s) + (r == s ? f : 0.)));
    }
    d.maxima[p] = bound;
}

__global__ void marginal(Space d, int side, double cutoff, double* weights, int* flags)
{
    using Sum = cub::BlockReduce<double, threads>;
    __shared__ Sum::TempStorage scratch;
    const int row = blockIdx.x;
    const int cols = d.state->count[1];
    double sum = 0;
    if (row < d.state->count[side])
    {
        for (int j = threadIdx.x; j < d.state->count[1 - side]; j += threads)
        {
            double v = d.coeff[side ? j * cols + row : row * cols + j];
            sum += v * v;
        }
    }
    double norm = sqrt(Sum(scratch).Sum(sum));
    if (!threadIdx.x)
    {
        weights[row] = norm;
        flags[row] = static_cast<int>(norm > cutoff);
    }
}

// Each retained parent gets a disjoint bounded segment. Order within the
// segment is immaterial because the radix sort precedes every remap.
__global__ void candidates(Space d, int side, double cutoff, const double* weights, const int* flags,
                           const int* offsets, int stride, Mask* keys)
{
    int row = blockIdx.x;
    if (!flags[row] || d.state->skip_selection)
        return;
    internal::emit_candidates(d.spin[side].masks[row], d.n, d.occ, d.g, d.maxima, weights[row], cutoff,
                              keys + offsets[row] * stride);
}
__global__ void validate_count(Space d, int side, const Mask* unique)
{
    auto& c = *d.state;
    int& count = c.next[side];
    if (c.skip_selection)
    {
        count = c.count[side];
        return;
    }
    if (count && unique[count - 1] == invalid)
        --count;
    if (count > d.cap)
        c.failure = capacity_error;
    if (!count)
        c.failure = empty_space;
}
__global__ void remap(Space d, int side, const int* flags, const Mask* keys)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto& c = *d.state;
    if (i >= d.cap || c.failure)
        return;
    auto spin = d.spin[side];
    if (c.skip_selection)
    {
        spin.remap[i] = i;
        return;
    }
    int lo = 0;
    int hi = c.next[side];
    if (flags[i])
    {
        Mask old = spin.masks[i];
        while (lo < hi)
        {
            int mid = (lo + hi) / 2;
            if (keys[mid] < old)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }
    }
    spin.remap[i] = flags[i] ? lo : -1;
    if (i < c.next[side])
        spin.masks[i] = keys[i];
}
__global__ void scatter(Space d)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    auto& c = *d.state;
    if (t >= d.active() || c.failure)
        return;
    int a = d.spin[0].remap[t / c.count[1]];
    int b = d.spin[1].remap[t % c.count[1]];
    if (a >= 0 && b >= 0)
        d.direction[a * c.next[1] + b] = d.coeff[t];
}
__global__ void begin_solve(Space d, double decay, double tol)
{
    auto& c = *d.state;
    if (c.failure)
        return;
    bool stable = true;
    for (int side = 0; side < 2; ++side)
    {
        stable &= 100 * abs(c.next[side] - c.count[side]) < c.count[side];
        c.count[side] = c.next[side];
    }
    c.final = (c.cycles != 0) && (stable || c.cycles >= d.n);
    c.tolerance = c.final ? tol : fmax(c.tolerance * decay, 100 * tol);
    c.k = c.iterations = 0;
    c.previous = 0;
    c.last_macro = c.energy;
}

// A warp compacts each row in target order, singles followed by doubles.
__global__ void connect(Space d)
{
    int side = blockIdx.y;
    int row = blockIdx.x;
    int lane = threadIdx.x;
    int count = d.state->count[side];
    if (row >= count || d.state->failure)
        return;
    auto spin = d.spin[side];
    Mask s = spin.masks[row];
    if (!lane)
    {
        double e = 0;
        for (Mask p = s; p; p &= p - 1)
        {
            int i = first(p);
            e += d.h[i * d.n + i];
            for (Mask q = p & (p - 1); q; q &= q - 1)
            {
                int j = first(q);
                e += d.eri(i, i, j, j) - d.eri(i, j, j, i);
            }
        }
        spin.energy[row] = e;
    }
    int used = 0;
    for (int rank = 1; rank <= 2; ++rank)
    {
        for (int base = 0; base < count; base += 32)
        {
            int l = base + lane;
            Mask t = l < count ? spin.masks[l] : s;
            Mask holes = s & ~t;
            Mask parts = t & ~s;
            bool match = __popcll(holes) == rank;
            unsigned bits = warp::ballot(match);
            if (match)
            {
                int i = first(holes);
                int a = first(parts);
                int sign = internal::excitation_sign(s, i, a);
                double v = 0;
                if (rank == 1)
                {
                    v = d.h[i * d.n + a];
                    for (Mask p = s & t; p; p &= p - 1)
                    {
                        int j = first(p);
                        v += d.eri(i, a, j, j) - d.eri(i, j, j, a);
                    }
                }
                else
                {
                    int j = first(holes & (holes - 1));
                    int b = first(parts & (parts - 1));
                    sign *= internal::excitation_sign(s ^ (Mask{1} << i) ^ (Mask{1} << a), j, b);
                    v = d.eri(i, a, j, b) - d.eri(i, b, j, a);
                }
                int slot = used + __popc(bits & ((1u << lane) - 1));
                spin.links[row * d.cap + slot] = {v, l, i * d.n + a, sign};
            }
            used += __popc(bits);
        }
        if (!lane)
            (rank == 1 ? spin.singles : spin.total)[row] = used;
    }
}
__global__ void diagonal(Space d)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= d.active() || d.state->failure)
        return;
    int i = t / d.state->count[1];
    int j = t % d.state->count[1];
    auto a = d.spin[0];
    auto b = d.spin[1];
    double v = a.energy[i] + b.energy[j];
    for (Mask p = a.masks[i]; p; p &= p - 1)
    {
        for (Mask q = b.masks[j]; q; q &= q - 1)
            v += d.eri(first(p), first(p), first(q), first(q));
    }
    d.diag[t] = v;
}
__global__ void seed(Space d, cudaGraphConditionalHandle inner)
{
    using Min = cub::BlockReduce<cub::KeyValuePair<int, double>, threads>;
    __shared__ Min::TempStorage scratch;
    if (!d.state->cycles && !d.state->failure)
    {
        cub::KeyValuePair<int, double> best(0, d.diag[0]);
        for (int t = threadIdx.x; t < d.active(); t += threads)
        {
            if (d.diag[t] < best.value)
                best = {t, d.diag[t]};
        }
        auto result = Min(scratch).Reduce(best, cub::ArgMin());
        if (!threadIdx.x)
        {
            d.direction[0] = 0;
            d.direction[result.key] = 1;
            d.direction[0] += 1e-5;
            d.direction[d.active() - 1] -= 1e-5;
        }
    }
    if (!threadIdx.x)
        cudaGraphSetConditional(inner, static_cast<unsigned int>(d.state->failure == success));
}

__global__ void normalize(Space d)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= d.size)
        return;
    double v = t < d.active() ? d.direction[t] / d.state->length : 0.;
    d.direction[t] = v;
    d.basis[static_cast<std::size_t>(d.state->k) * d.size + t] = v;
}

// One warp gathers one output determinant. No atomics on amplitudes.
__global__ void action(Space d)
{
    int t = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (t >= d.size)
        return;
    double sum = 0;
    if (t < d.active())
    {
        int cols = d.state->count[1];
        int i = t / cols;
        int j = t % cols;
        if (!lane)
            sum = d.diag[t] * d.direction[t];
        for (int side = 0; side < 2; ++side)
        {
            auto spin = d.spin[side];
            int row = side ? j : i;
            Mask spectator = d.spin[1 - side].masks[side ? i : j];
            for (int l = lane; l < spin.total[row]; l += 32)
            {
                auto link = spin.links[row * d.cap + l];
                double v = link.value;
                if (l < spin.singles[row])
                {
                    for (Mask p = spectator; p; p &= p - 1)
                        v += d.g[(link.pair * d.n + first(p)) * d.n + first(p)];
                }
                sum += link.sign * v * d.direction[side ? i * cols + link.target : link.target * cols + j];
            }
        }
        int nb = d.spin[1].singles[j];
        for (int l = lane; l < d.spin[0].singles[i] * nb; l += 32)
        {
            auto a = d.spin[0].links[i * d.cap + l / nb];
            auto b = d.spin[1].links[j * d.cap + l % nb];
            sum += a.sign * b.sign * d.g[a.pair * d.n * d.n + b.pair] * d.direction[a.target * cols + b.target];
        }
        for (int step = 16; step; step /= 2)
            sum += warp::shuffle_down(sum, step);
    }
    if (!lane)
    {
        d.image[t] = sum;
        d.images[static_cast<std::size_t>(d.state->k) * d.size + t] = sum;
    }
}

// Pad with a diagonal above the active block's induced infinity norm.
__global__ void project(Space d)
{
    int i = threadIdx.x;
    int m = d.state->k + 1;
    if (i < m)
        d.projected[(m - 1) * d.width + i] = d.dots[i];
    __syncthreads();
    double bound = 0;
    for (int j = 0; j < d.width; ++j)
    {
        double v = (i < m && j < m) ? d.projected[max(i, j) * d.width + min(i, j)] : 0.;
        if (i < d.width)
            d.ritz[i + j * d.width] = v;
        bound += fabs(v);
    }
    for (int step = 16; step; step /= 2)
        bound = fmax(bound, warp::shuffle_xor(bound, step));
    if (i >= m && i < d.width)
        d.ritz[i + i * d.width] = bound + fmax(1., bound);
}
__global__ void residual(Space d)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < d.size)
        d.direction[t] -= d.values[0] * d.coeff[t];
}
__global__ void assess(Space d)
{
    auto& c = *d.state;
    ++c.actions;
    ++c.iterations;
    c.energy = d.values[0];
    if (c.info || !isfinite(c.energy) || !isfinite(c.norm) || !(c.length > 0))
        c.failure = projection_error;
    c.stop = c.norm < sqrt(c.tolerance) && (fabs(c.energy - c.previous) < c.tolerance || c.norm < c.tolerance);
    c.previous = c.energy;
}
__global__ void precondition(Space d, double shift)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= d.active())
        return;
    double delta = d.diag[t] - d.state->energy + shift;
    d.direction[t] /= copysign(fmax(fabs(delta), 1.e-12), delta);
}
__global__ void advance(Space d, int limit, cudaGraphConditionalHandle inner)
{
    auto& c = *d.state;
    if (++c.k >= min(d.width, d.active()))
    {
        c.k = 0;
    }
    else if (c.length < 1e-14 && !c.stop)
    {
        if (c.norm < sqrt(c.tolerance))
        {
            c.stop = true;
        }
        else
        {
            c.failure = dependent;
        }
    }
    if (!c.stop && !c.failure && c.iterations >= limit)
        c.failure = exhausted;
    cudaGraphSetConditional(inner, static_cast<unsigned int>(c.failure == success && !c.stop));
}
__global__ void restart(Space d)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (d.state->k || t >= d.size)
        return;
    d.direction[t] = d.coeff[t];
    for (int j = 0; j < d.width; ++j)
    {
        auto off = static_cast<std::size_t>(j) * d.size + t;
        d.basis[off] = d.images[off] = 0;
    }
}
__global__ void finish(Space d, double tol, cudaGraphConditionalHandle outer)
{
    auto& c = *d.state;
    if (!c.final)
        ++c.cycles;
    c.skip_selection = (c.count[0] == d.full && c.count[1] == d.full) || fabs(c.energy - c.last_macro) < 1000 * tol;
    cudaGraphSetConditional(outer, static_cast<unsigned int>(!c.final && c.failure == success));
}

void library(int status, const char* operation)
{
    if (status)
        throw std::runtime_error(std::string("SelectedCI: ") + operation + " status " + std::to_string(status));
}

struct Workspace
{
    std::vector<void*> arrays;
    std::size_t bytes = 0;
    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    syevjInfo_t jacobi{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaStream_t capturing{};

    template <class T>
    T* allocate(std::size_t count)
    {
        if (count > (SIZE_MAX - bytes) / sizeof(T))
            throw std::length_error("SelectedCI: workspace overflow");
        arrays.push_back(nullptr);
        ATV_CUDA_CHECK(device_malloc(&arrays.back(), count * sizeof(T)));
        bytes += count * sizeof(T);
        return static_cast<T*>(arrays.back());
    }
    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace()
    {
        if (capturing)
        {
            cudaGraph_t abandoned{};
            cudaStreamEndCapture(capturing, &abandoned);
        }
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        if (jacobi)
            cusolverDnDestroySyevjInfo(jacobi);
        if (solver)
            cusolverDnDestroy(solver);
        if (blas)
            cublasDestroy(blas);
        for (auto* p : arrays)
            cudaFree(p);
    }
    void begin(cudaGraph_t body, cudaStream_t stream, cudaGraphNode_t* after = nullptr)
    {
        ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, body, after, nullptr, after ? 1 : 0,
                                                     cudaStreamCaptureModeThreadLocal));
        capturing = stream;
    }
    void end()
    {
        cudaGraph_t captured{};
        auto status = cudaStreamEndCapture(capturing, &captured);
        capturing = nullptr;
        ATV_CUDA_CHECK(status);
    }
};

cudaGraph_t while_body(cudaGraph_t graph, cudaGraphConditionalHandle handle, cudaGraphNode_t& node,
                       const std::vector<cudaGraphNode_t>& deps)
{
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    params.conditional.handle = handle;
    ATV_CUDA_CHECK(cudaGraphAddNode(&node, graph, deps.data(), nullptr, deps.size(), &params));
    return params.conditional.phGraph_out[0];
}
} // namespace

void SelectedCI::evaluate(const SCFWorkspace& ws, cuda::Context& ctx, cuda::Frame& /*frame*/)
{
    auto* const stream = static_cast<cudaStream_t>(ctx.stream);
    int n = ws.n;
    int occ = ws.n_occ;
    if (n < 1 || n > cpu::scf::internal::selected_ci_max_orbitals || occ < 1 || occ > n || !ws.C || !ws.ERI ||
        !ws.Hcore || !ws.d_V_nuc)
        throw std::invalid_argument("SelectedCI: require live RHF integrals and 1 to 56 MOs");
    Workspace w;
    Space d{};
    d.n = n;
    d.occ = occ;
    d.full = cpu::scf::choose(n, occ);
    int cap = d.cap = static_cast<int>(std::min<long long>(max_strings(), d.full));
    int size = d.size = cap * cap;
    int width = d.width = std::min(size, max_space());
    const int holes = occ * (n - occ);
    const int stride = 1 + holes + holes * (occ - 1) * (n - occ - 1) / 4;
    const int keys = cap * stride;
    const int blocks = (size + threads - 1) / threads;
    const std::size_t vectors = static_cast<std::size_t>(size) * width;
    auto* c = d.state = w.allocate<Control>(1);
    for (auto& spin : d.spin)
    {
        spin.masks = w.allocate<Mask>(cap);
        spin.remap = w.allocate<int>(cap);
        spin.singles = w.allocate<int>(cap);
        spin.total = w.allocate<int>(cap);
        spin.energy = w.allocate<double>(cap);
        spin.links = w.allocate<Link>(size);
    }
    auto* flags = w.allocate<int>(cap);
    auto* offsets = w.allocate<int>(cap);
    auto* weights = w.allocate<double>(cap);
    auto* input = w.allocate<Mask>(keys);
    auto* sorted = w.allocate<Mask>(keys);
    std::size_t scan = 0;
    std::size_t sort = 0;
    std::size_t unique = 0;
    ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, scan, flags, offsets, cap, stream));
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, sort, input, sorted, keys, 0, 64, stream));
    ATV_CUDA_CHECK(cub::DeviceSelect::Unique(nullptr, unique, sorted, input, c->next, keys, stream));
    auto* temp = w.allocate<char>(std::max({scan, sort, unique}));
    int square = n * n;
    int fourth = square * square;
    d.h = w.allocate<double>(square);
    d.g = w.allocate<double>(fourth);
    d.maxima = w.allocate<double>(square);
    auto* ping = w.allocate<double>(fourth);
    for (auto* p : {&d.coeff, &d.diag, &d.direction, &d.image})
        *p = w.allocate<double>(size);
    d.basis = w.allocate<double>(vectors);
    d.images = w.allocate<double>(vectors);
    d.projected = w.allocate<double>(width * width);
    d.ritz = w.allocate<double>(width * width);
    d.values = w.allocate<double>(width);
    d.dots = w.allocate<double>(width);
    library(cublasCreate(&w.blas), "cuBLAS create");
    library(cublasSetStream(w.blas, stream), "cuBLAS stream");
    constexpr int workspace = 4 * 1024 * 1024;
    library(cublasSetWorkspace(w.blas, w.allocate<char>(workspace), workspace), "cuBLAS workspace");
    library(cusolverDnCreate(&w.solver), "cuSOLVER create");
    library(cusolverDnSetStream(w.solver, stream), "cuSOLVER stream");
    library(cusolverDnCreateSyevjInfo(&w.jacobi), "Jacobi create");
    library(cusolverDnXsyevjSetTolerance(w.jacobi, 1.e-14), "Jacobi tolerance");
    library(cusolverDnXsyevjSetSortEig(w.jacobi, 1), "Jacobi ordering");
    int lwork = 0;
    library(cusolverDnDsyevjBatched_bufferSize(w.solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, width,
                                               d.ritz, width, d.values, &lwork, w.jacobi, 1),
            "Jacobi query");
    auto* work = w.allocate<double>(std::max(1, lwork));

    // A^T C contracts the fastest AO axis and puts its MO last. One full
    // rotation restores the original index order without a transpose kernel.
    const double one = 1;
    const double zero = 0;
    auto rotate = [&](const double* a, double* b, int rows) {
        library(cublasDgemm(w.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, n, &one, a, n, ws.C, n, &zero, b, rows),
                "AO to MO");
    };
    rotate(ws.Hcore, ping, n);
    rotate(ping, d.h, n);
    rotate(ws.ERI, ping, n * square);
    rotate(ping, d.g, n * square);
    rotate(d.g, ping, n * square);
    rotate(ping, d.g, n * square);
    library(cublasSetPointerMode(w.blas, CUBLAS_POINTER_MODE_DEVICE), "cuBLAS scalars");
    initialize<<<1, 1, 0, stream>>>(d, start_tol());
    pair_bounds<<<(square + threads - 1) / threads, threads, 0, stream>>>(d);
    ATV_CUDA_CHECK(cudaGetLastError());

    ATV_CUDA_CHECK(cudaGraphCreate(&w.graph, 0));
    cudaGraphConditionalHandle outer = 0;
    cudaGraphConditionalHandle inner = 0;
    cudaGraphNode_t macro = nullptr;
    cudaGraphNode_t iteration = nullptr;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&outer, w.graph, 1, cudaGraphCondAssignDefault));
    auto* body = while_body(w.graph, outer, macro, {});
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&inner, body, 0, cudaGraphCondAssignDefault));
    w.begin(body, stream);
    for (int side = 0; side < 2; ++side)
    {
        marginal<<<cap, threads, 0, stream>>>(d, side, ci_coeff_cutoff(), weights, flags);
        ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temp, scan, flags, offsets, cap, stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(input, 0xff, keys * sizeof(Mask), stream));
        candidates<<<cap, threads, 0, stream>>>(d, side, select_cutoff(), weights, flags, offsets, stride, input);
        ATV_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(temp, sort, input, sorted, keys, 0, 64, stream));
        ATV_CUDA_CHECK(cub::DeviceSelect::Unique(temp, unique, sorted, input, c->next + side, keys, stream));
        validate_count<<<1, 1, 0, stream>>>(d, side, input);
        remap<<<(cap + threads - 1) / threads, threads, 0, stream>>>(d, side, flags, input);
    }
    ATV_CUDA_CHECK(cudaMemsetAsync(d.direction, 0, size * sizeof(double), stream));
    scatter<<<blocks, threads, 0, stream>>>(d);
    begin_solve<<<1, 1, 0, stream>>>(d, tol_decay_rate(), tol());
    connect<<<dim3(cap, 2), 32, 0, stream>>>(d);
    diagonal<<<blocks, threads, 0, stream>>>(d);
    ATV_CUDA_CHECK(cudaMemsetAsync(d.basis, 0, vectors * sizeof(double), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(d.images, 0, vectors * sizeof(double), stream));
    seed<<<1, threads, 0, stream>>>(d, inner);
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* tails = nullptr;
    std::size_t count = 0;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &tails, nullptr, &count));
    std::vector<cudaGraphNode_t> deps(tails, tails + count);
    w.end();

    w.begin(while_body(body, inner, iteration, deps), stream);
    auto norm = [&](double* out) { library(cublasDnrm2(w.blas, size, d.direction, 1, out), "norm"); };
    auto gemv = [&](cublasOperation_t op, const double* matrix, const double* x, double* y, bool subtract = false) {
        library(cublasDgemv(w.blas, op, size, width, subtract ? &c->minus : &c->one, matrix, size, x, 1,
                            subtract ? &c->one : &c->zero, y, 1),
                "Davidson projection");
    };
    norm(&c->length);
    normalize<<<blocks, threads, 0, stream>>>(d);
    action<<<(size + 3) / 4, threads, 0, stream>>>(d);
    gemv(CUBLAS_OP_T, d.basis, d.image, d.dots);
    project<<<1, 32, 0, stream>>>(d);
    library(cusolverDnDsyevjBatched(w.solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, width, d.ritz, width,
                                    d.values, work, lwork, &c->info, w.jacobi, 1),
            "Jacobi solve");
    gemv(CUBLAS_OP_N, d.basis, d.ritz, d.coeff);
    gemv(CUBLAS_OP_N, d.images, d.ritz, d.direction);
    residual<<<blocks, threads, 0, stream>>>(d);
    norm(&c->norm);
    assess<<<1, 1, 0, stream>>>(d);
    precondition<<<blocks, threads, 0, stream>>>(d, level_shift());
    for (int pass = 0; pass < 2; ++pass)
    {
        gemv(CUBLAS_OP_T, d.basis, d.direction, d.dots);
        gemv(CUBLAS_OP_N, d.basis, d.dots, d.direction, true);
    }
    norm(&c->length);
    advance<<<1, 1, 0, stream>>>(d, max_iter(), inner);
    restart<<<blocks, threads, 0, stream>>>(d);
    w.end();
    w.begin(body, stream, &iteration);
    finish<<<1, 1, 0, stream>>>(d, tol(), outer);
    w.end();
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaGraphInstantiate(&w.exec, w.graph, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(w.exec, stream));

    Control host{};
    double nuclear = 0.0;
    auto retrieve = [&](auto* dst, const auto* src, std::size_t len) {
        ATV_CUDA_CHECK(cudaMemcpyAsync(dst, src, len * sizeof(*src), cudaMemcpyDeviceToHost, stream));
    };
    retrieve(&host, c, 1);
    retrieve(&nuclear, ws.d_V_nuc, 1);
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    switch (host.failure)
    {
    case capacity_error:
        throw std::length_error("SelectedCI: increase max_strings");
    case empty_space:
        throw std::runtime_error("SelectedCI: pruning removed all strings");
    case projection_error:
        throw std::runtime_error("SelectedCI: invalid direction or projected eigensolve failure");
    case dependent:
        throw std::runtime_error("SelectedCI: dependent Davidson direction");
    case exhausted:
        throw std::runtime_error("SelectedCI: Davidson iteration limit reached");
    case success:
        break;
    }
    result_.alpha.resize(host.count[0]);
    result_.beta.resize(host.count[1]);
    result_.coefficients.resize(host.count[0] * host.count[1]);
    orbitals_.resize(square);
    retrieve(result_.alpha.data(), d.spin[0].masks, result_.alpha.size());
    retrieve(result_.beta.data(), d.spin[1].masks, result_.beta.size());
    retrieve(result_.coefficients.data(), d.coeff, result_.coefficients.size());
    retrieve(orbitals_.data(), ws.C, square);
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    result_.e_tot = host.energy + nuclear;
    result_.residual = host.norm;
    result_.macrocycles = host.cycles;
    result_.matvecs = host.actions;
    result_.workspace_bytes = w.bytes;
}
#else
void SelectedCI::evaluate(const SCFWorkspace&, cuda::Context&, cuda::Frame&)
{
    throw std::runtime_error("SelectedCI requires CUDA 12.4 conditional graphs");
}
#endif

cpu::scf::SelectedCIResult SelectedCI::calc_energy(cpu::Frame& frame)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) { return calc_energy(native); });
    orbitals_.clear();
    rhf_.energy_available_ = false;
    rhf_.cache_host_types(frame);
    try
    {
        rhf_.setup_pass(frame);
        auto& ctx = rhf_.backend_->context();
        ctx.exec.forces_requested = false;
        ctx.exec.stress_requested = false;
        rhf_.drive_loop_(ctx, rhf_.backend_->frame(), rhf_.max_iter(), false, true, this);
        rhf_.release_backend_();
    }
    catch (...)
    {
        orbitals_.clear();
        rhf_.energy_available_ = false;
        ATV::detail::cleanup("cuda::scf::SelectedCI", [&] { rhf_.release_backend_(); });
        throw;
    }
    result_.publish(frame, rhf_.energy());
    return std::move(result_);
}
} // namespace ATV::cuda::scf
