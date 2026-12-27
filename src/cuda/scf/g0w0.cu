#include "atomiverse/core/units.h"
#include "atomiverse/cuda/scf/g0w0.cuh"
#include "atomiverse/cuda/scf/internal/g0w0.cuh"
#include "internal/casida_kernels.cuh"
#include "response_scratch.cuh"
#include <algorithm>
#include <cooperative_groups.h>
#include <cub/block/block_reduce.cuh>

namespace ATV::cuda::scf {
namespace internal {
namespace {
constexpr int threads = 256;

__device__ int pair_index(int p, int m) {
    const int hi = max(p, m);
    return hi * (hi + 1) / 2 + min(p, m);
}

// Keep just one column per unordered MO pair. Extract the Casida
// block in the same smaller-index-first order used by gaps().
__global__ void pack_pairs(const double* full, double* packed, double* matrix,
                           int n, int o, int k) {
    const int v = n - o;
    const int pm = blockIdx.y + blockIdx.z * n;
    const int p = pm % n, m = pm / n;
    if (p > m)
        return;
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= k)
        return;
    double value = full[u + size_t(k) * pm];
    packed[u + size_t(k) * pair_index(p, m)] = value;
    if (p < o && m >= o) {
        int col = o <= v ? p + o * (m - o) : m - o + v * p;
        matrix[u + size_t(k) * col] = value;
    }
}
__global__ void normalize(double* modes, const double* scale,
                          const double* omega, int k) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= k)
        return;
    for (int s = blockIdx.y; s < k; s += gridDim.y)
        modes[u + size_t(s) * k] *= transition_scale(scale[u], omega[s]);
}
__global__ void square_weights(double* weights, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        weights[i] *= weights[i];
}

// A resident grid distributes every (p,m,s) sum over tiles. The first
// barrier completes all block contributions, the second publishes the
// new secant points before any block reads them.
__global__ void solve(int n, int o, int k, const double* eps,
                      const double* omega, const double* weights,
                      Quasiparticle* q, int* status) {
    auto grid = cooperative_groups::this_grid();
    using Reduce = cub::BlockReduce<double, threads>;
    __shared__ typename Reduce::TempStorage scratch;
    const int tiles = (n * k + threads - 1) / threads;
    for (int p = grid.thread_rank(); p < n; p += grid.size()) {
        q[p] = {};
        q[p].energy = q[p].eps = eps[p];
        q[p].unstable = status[0] != 0;
    }
    if (grid.thread_rank() == 0)
        status[2] = n;
    grid.sync();
    if (status[0])
        return;
    for (int eval = 0; eval <= 101 && status[2]; ++eval) {
        for (int task = blockIdx.x; task < n * tiles; task += gridDim.x) {
            int p = task / tiles;
            if (q[p].done)
                continue;
            int i = (task % tiles) * threads + threadIdx.x;
            double term = 0;
            if (i < n * k) {
                int m = i / k, s = i % k;
                term = spectral_term(weights[size_t(pair_index(p, m)) * k + s],
                                     q[p].energy, eps[m], omega[s], m < o);
            }
            double sum = Reduce(scratch).Sum(term);
            if (!threadIdx.x)
                atomicAdd(&q[p].sigma, sum);
            __syncthreads();
        }
        grid.sync();
        for (int p = grid.thread_rank(); p < n; p += grid.size()) {
            if (!q[p].done) {
                q[p].advance(eval);
                if (q[p].done)
                    atomicSub(status + 2, 1);
            }
        }
        grid.sync();
    }
}
} // namespace
} // namespace internal

cpu::scf::G0W0Result G0W0<RHF>::run() const {
    using namespace internal;
    const auto& ws = mf_.reference_();
    int n = ws.n, o = ws.n_occ, k = screening_size(n, o);
    const int v = n - o, x = std::min(o, v), y = n - x, n2 = n * n,
              pairs = n * (n + 1) / 2;
    const double *cx = ws.C + (o <= v ? 0 : n * o),
                 *cy = ws.C + (o <= v ? n * o : 0);
    // Ping-pong the four quarter transforms. Reuse the first buffer
    // for packed integrals and eigenvectors, the second for weights.
    const size_t full = size_t(k) * n2, packed = size_t(k) * pairs,
                 square = size_t(k) * k;
    const size_t first = std::max(size_t(x) * n * n2, packed + square);
    ResponseScratch<Quasiparticle> s;
    s.initialize(first + full + 4 * k, 3, n);
    auto stream = s.stream;
    double *a = s.data, *b = a + first, *matrix = a + packed, *d = b + full,
           *diag = d + 2 * k, *omega = diag + k;
    constexpr auto mode = CUSOLVER_EIG_MODE_VECTOR;
    constexpr auto lower = CUBLAS_FILL_MODE_LOWER;
    int lwork = 0;
    check_library(cusolverDnDsyevd_bufferSize(s.solver, mode, lower, k, matrix,
                                              k, omega, &lwork),
                  "G0W0 workspace");
    if (lwork < 1)
        throw std::length_error("G0W0 invalid solver workspace");
    ATV_CUDA_CHECK(device_malloc(&s.work, size_t(lwork) * sizeof(double)));
    int device, per_sm;
    cudaDeviceProp props{};
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, solve,
                                                                 threads, 0));
    if (!props.cooperativeLaunch || !per_sm)
        throw std::runtime_error("G0W0 requires cooperative launch");
    int blocks = std::min(n * ((n * k + threads - 1) / threads),
                          per_sm * props.multiProcessorCount);
    ATV_CUDA_CHECK(cudaMemsetAsync(s.status, 0, 3 * sizeof(int), stream));
    const double one = 1, zero = 0;
    constexpr auto N = CUBLAS_OP_N, T = CUBLAS_OP_T;
    check_library(cublasDgemm(s.blas, T, N, x, n * n2, n, &one, cx, n, ws.ERI,
                              n, &zero, a, x),
                  "G0W0 mu");
    check_library(cublasDgemmStridedBatched(s.blas, N, N, x, y, n, &one, a, x,
                                            x * n, cy, n, 0, &zero, b, x, k,
                                            n2),
                  "G0W0 nu");
    check_library(cublasDgemmStridedBatched(s.blas, N, N, k, n, n, &one, b, k,
                                            k * n, ws.C, n, 0, &zero, a, k,
                                            k * n, n),
                  "G0W0 lambda");
    check_library(cublasDgemm(s.blas, N, N, k * n, n, n, &one, a, k * n, ws.C,
                              n, &zero, b, k * n),
                  "G0W0 sigma");
    dim3 tiles((k + threads - 1) / threads, n, n);
    pack_pairs<<<tiles, threads, 0, stream>>>(b, a, matrix, n, o, k);
    gaps<<<tiles.x, threads, 0, stream>>>(ws.eig, o, v, d, s.status);
    casida<<<dim3((k + 31) / 32, (k + 7) / 8), dim3(32, 8), 0, stream>>>(
        matrix, d, k, diag, s.status);
    ATV_CUDA_CHECK(cudaGetLastError());
    check_library(cusolverDnDsyevd(s.solver, mode, lower, k, matrix, k, omega,
                                   s.work, lwork, s.status + 1),
                  "G0W0 Dsyevd");
    roots<<<tiles.x, threads, 0, stream>>>(omega, k, s.status);
    normalize<<<dim3(tiles.x, std::min(k, 65535)), threads, 0, stream>>>(
        matrix, d + k, omega, k);
    ATV_CUDA_CHECK(cudaGetLastError());
    check_library(cublasDgemm(s.blas, T, N, k, pairs, k, &one, matrix, k, a, k,
                              &zero, b, k),
                  "G0W0 transition densities");
    square_weights<<<(packed + threads - 1) / threads, threads, 0, stream>>>(
        b, packed);
    auto eps = ws.eig;
    void* args[] = {&n, &o, &k, &eps, &omega, &b, &s.device, &s.status};
    ATV_CUDA_CHECK(
        cudaLaunchCooperativeKernel(solve, blocks, threads, args, 0, stream));
    s.retrieve(n);
    cpu::scf::G0W0Result out;
    out.n_occ = o;
    out.converged = true;
    for (int p = 0; p < n; ++p) {
        const auto& q = s.host[p];
        if (q.unstable)
            throw std::runtime_error("G0W0 unstable response");
        out.converged &= q.converged;
        out.mf_energy_ha.push_back(q.eps);
        out.qp_energy_ha.push_back(q.energy);
    }
    const double h = out.qp_energy_ha[o - 1], l = out.qp_energy_ha[o];
    out.ip_ev = -h * units::kHartreeInEv;
    out.ea_ev = l * units::kHartreeInEv;
    out.gap_ev = (l - h) * units::kHartreeInEv;
    return out;
}
} // namespace ATV::cuda::scf
