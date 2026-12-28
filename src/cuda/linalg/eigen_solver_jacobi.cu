/// @file cuda/linalg/eigen_solver_jacobi.cu
/// @brief Shared-memory cyclic Jacobi kernel, occupancy and cooperative launch.

#include "atomiverse/cuda/linalg/eigen_solver.cuh"

#include "atomiverse/cuda/device/error.cuh"
#include "internal/eigen_solver_constants.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cooperative_groups.h>
#include <atomiverse/cuda/device/compat/cub/block/block_radix_sort.cuh>
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cuda/functional.h>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::linalg
{
using internal::kMaxSweeps;
using internal::kRelativeTolerance;
using internal::kThreads;

namespace
{
constexpr int kDenseLimit = EigenSolver::jacobi_limit;
constexpr int kMaxPairs = (kDenseLimit + 1) / 2;
/// @brief A cooperative grid owns a cyclic Jacobi solve; all convergence is device-side.
///
/// A round contains disjoint coordinate pairs. Each unordered pair of pairs
/// has one owner that loads its old 2x2 block, applies both rotations and
/// writes it and its transpose. Those blocks never overlap, so no matrix
/// ping-pong is needed. Eigenvector tasks own one row and one column
/// pair. Barriers separate every round. CUB owns reductions and final sorting.
/// Each block replicates the small rotation table before any tile changes.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel; its rounds share the grid barriers
__global__ void cyclic_jacobi_kernel(const double* H, double* work, double* out, double* eig, int n, int* status,
                                     bool sorted)
{
    using Reduce = cub::BlockReduce<double, kThreads>;
    using Sort = cub::BlockRadixSort<double, kThreads, 1, int>;
    __shared__ union {
        Reduce::TempStorage reduce;
        Sort::TempStorage sort;
    } storage;
    __shared__ int left[kMaxPairs], right[kMaxPairs];
    __shared__ double cosine[kMaxPairs], sine[kMaxPairs], tangent[kMaxPairs];
    __shared__ int permutation[kThreads];
    __shared__ double scale, threshold2;
    __shared__ int done;
    const auto grid = cooperative_groups::this_grid();
    const int leading = n;
    double* A = work;
    double* C = out;
    const int tid = threadIdx.x;
    const int rank = blockIdx.x * kThreads + tid;
    const int stride = gridDim.x * kThreads;
    const int nn = n * n;
    if (rank == 0)
        status[0] = status[1] = 0;

    // At most one partial per lane. Replicate the final reduction so every
    // block takes the same convergence branch without a host readback.
    double* partials = work + nn;
    auto reduce_grid = [&](double value, auto op) {
        const double block = Reduce(storage.reduce).Reduce(value, op);
        if (tid == 0)
            partials[blockIdx.x] = block;
        grid.sync();
        const double part = tid < gridDim.x ? partials[tid] : 0.;
        const double result = Reduce(storage.reduce).Reduce(part, op);
        grid.sync();
        return result;
    };
    grid.sync();

    double local_max = 0;
    for (int ij = rank; ij < nn; ij += stride)
    {
        const int i = ij % n;
        const int j = ij / n;
        const double value = H[i >= j ? ij : j + i * n];
        if (!isfinite(value))
        {
            atomicExch(status, n + 2);
        }
        else
        {
            local_max = fmax(local_max, fabs(value));
        }
    }
    const double maximum = reduce_grid(local_max, ::cuda::maximum<>{});
    if (tid == 0)
        scale = maximum == 0 ? 1 : maximum;
    __syncthreads();
    if (*status != 0)
        return;

    const auto add = [](double a, double b) { return a + b; };
    double local_norm2 = 0;
    for (int ij = rank; ij < nn; ij += stride)
    {
        const int i = ij % n;
        const int j = ij / n;
        const double value = H[i >= j ? ij : j + i * n] / scale;
        A[i + j * leading] = value;
        C[i + j * leading] = i == j ? 1 : 0;
        local_norm2 = fma(value, value, local_norm2);
    }
    const double norm2 = reduce_grid(local_norm2, add);
    if (tid == 0)
        threshold2 = kRelativeTolerance * kRelativeTolerance * norm2;
    __syncthreads();

    const int padded = n + (n & 1);
    const int pairs = padded / 2;
    for (int sweep = 0; sweep <= kMaxSweeps; ++sweep)
    {
        double off2 = 0;
        for (int ij = rank; ij < nn; ij += stride)
        {
            const int i = ij % n;
            const int j = ij / n;
            const double value = A[i + j * leading];
            if (!isfinite(value))
            {
                atomicExch(status, n + 2);
            }
            else if (i != j)
            {
                off2 = fma(value, value, off2);
            }
        }
        const double off_norm2 = reduce_grid(off2, add);
        if (tid == 0)
            done = static_cast<int>(off_norm2 <= threshold2);
        __syncthreads();
        if (*status != 0)
            return;
        if (done || sweep == kMaxSweeps)
            break;

        for (int round = 0; round < padded - 1; ++round)
        {
            if (tid < pairs)
            {
                const int i = tid == 0 ? padded - 1 : (round + tid) % (padded - 1);
                const int j = tid == 0 ? round : (round - tid + padded - 1) % (padded - 1);
                left[tid] = i;
                right[tid] = j;
                double t = 0;
                double c = 1;
                double s = 0;
                if (i < n && j < n)
                {
                    const double b = A[i + j * leading];
                    if (b != 0)
                    {
                        const double delta = 0.5 * (A[j + j * leading] - A[i + i * leading]);
                        t = b / (delta + copysign(hypot(delta, b), delta));
                        c = 1.0 / sqrt(::fma(t, t, 1.0));
                        s = t * c;
                    }
                }
                tangent[tid] = t;
                cosine[tid] = c;
                sine[tid] = s;
            }
            grid.sync();

            for (int task = rank; task < pairs * pairs; task += stride)
            {
                const int r = task / pairs;
                const int q = task % pairs;
                if (r > q)
                    continue;
                const int i = left[r];
                const int j = right[r];
                const int k = left[q];
                const int l = right[q];
                if (r == q)
                {
                    if (i < n && j < n)
                    {
                        const double b = A[i + j * leading];
                        A[i + i * leading] = fma(-tangent[r], b, A[i + i * leading]);
                        A[j + j * leading] = fma(tangent[r], b, A[j + j * leading]);
                        A[i + j * leading] = 0;
                        A[j + i * leading] = 0;
                    }
                    continue;
                }
                const double a00 = i < n && k < n ? A[i + k * leading] : 0;
                const double a01 = i < n && l < n ? A[i + l * leading] : 0;
                const double a10 = j < n && k < n ? A[j + k * leading] : 0;
                const double a11 = j < n && l < n ? A[j + l * leading] : 0;
                const double cr = cosine[r];
                const double sr = sine[r];
                const double cq = cosine[q];
                const double sq = sine[q];
                const double t00 = fma(-sr, a10, cr * a00);
                const double t01 = fma(-sr, a11, cr * a01);
                const double t10 = fma(sr, a00, cr * a10);
                const double t11 = fma(sr, a01, cr * a11);
                const double b00 = fma(-sq, t01, cq * t00);
                const double b01 = fma(sq, t00, cq * t01);
                const double b10 = fma(-sq, t11, cq * t10);
                const double b11 = fma(sq, t10, cq * t11);
                if (i < n && k < n)
                    A[i + k * leading] = A[k + i * leading] = b00;
                if (i < n && l < n)
                    A[i + l * leading] = A[l + i * leading] = b01;
                if (j < n && k < n)
                    A[j + k * leading] = A[k + j * leading] = b10;
                if (j < n && l < n)
                    A[j + l * leading] = A[l + j * leading] = b11;
            }
            // Rows are the fast dimension: adjacent lanes read/write adjacent
            // elements of the two eigenvector columns owned by this pair.
            for (int task = rank; task < n * pairs; task += stride)
            {
                const int row = task % n;
                const int pair = task / n;
                const int i = left[pair];
                const int j = right[pair];
                const double x = i < n ? C[row + i * leading] : 0;
                const double y = j < n ? C[row + j * leading] : 0;
                if (i < n)
                    C[row + i * leading] = fma(-sine[pair], y, cosine[pair] * x);
                if (j < n)
                    C[row + j * leading] = fma(sine[pair], x, cosine[pair] * y);
            }
            grid.sync();
        }
    }
    if (!done)
    {
        if (rank == 0)
            *status = n + 1;
        return;
    }

    grid.sync();
    double key[1] = {tid < n ? A[tid + tid * leading] * scale : HUGE_VAL};
    int column[1] = {tid};
    if (rank < n && !isfinite(key[0]))
        atomicExch(status, n + 2);
    grid.sync();
    if (*status != 0)
        return;
    if (!sorted)
    {
        if (rank < n)
            eig[tid] = key[0];
        return;
    }
    Sort(storage.sort).Sort(key, column);
    permutation[tid] = column[0];
    if (rank < n)
        eig[tid] = key[0];
    __syncthreads();
    // The Jacobi work matrix is dead after sorting. Reuse it for the
    // eigenvector column permutation instead of a second n*n allocation.
    for (int ij = rank; ij < nn; ij += stride)
    {
        const int row = ij % n;
        const int col = ij / n;
        A[row + col * leading] = C[row + permutation[col] * leading];
    }
    grid.sync();
    for (int ij = rank; ij < nn; ij += stride)
        out[ij] = A[ij % n + (ij / n) * leading];
}
} // namespace

int EigenSolver::jacobi_blocks(int n)
{
    int device = 0;
    int per_sm = 0;
    cudaDeviceProp props{};
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, cyclic_jacobi_kernel, kThreads, 0));
    const int tiles = (n * n + kThreads - 1) / kThreads;
    const int blocks = std::min({tiles, props.multiProcessorCount * per_sm, kThreads});
    if (!props.cooperativeLaunch || blocks < 2)
        throw std::runtime_error("CUDA SCF Jacobi requires a cooperative multi-block grid");
    return blocks;
}
void EigenSolver::launch_jacobi(int n, const double* matrix, double* vectors, double* values, cudaStream_t stream,
                                int blocks, double* work, int* status, bool sorted)
{
    void* args[] = {&matrix, &work, &vectors, &values, &n, &status, &sorted};
#ifdef ATV_GPU_HIP
    ATV_CUDA_CHECK(
        hipLaunchCooperativeKernel(reinterpret_cast<void*>(cyclic_jacobi_kernel), blocks, kThreads, args, 0, stream));
#else
    ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(cyclic_jacobi_kernel, blocks, kThreads, args, 0, stream));
#endif
}

} // namespace ATV::cuda::linalg
