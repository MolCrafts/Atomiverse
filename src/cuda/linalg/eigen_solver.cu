/// @file cuda/linalg/eigen_solver.cu
/// @brief Device symmetric eigendecomposition with bounded CUDA-only dispatch.
///
/// The small-matrix cuSOLVER Jacobi primitive is reused where measured
/// residency permits it. Larger supported matrices use a device-controlled
/// cyclic Jacobi sweep: the installed library downloads a norm per sweep.

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/linalg/eigen_solver.cuh"

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cooperative_groups.h>
#include <atomiverse/cuda/device/compat/cub/block/block_radix_sort.cuh>
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cuda/functional.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ATV {
namespace cuda {
namespace linalg {
namespace {
constexpr int kThreads = 256;
// Above one warp, batched syevj downloads the off-diagonal norm and
// synchronizes the stream between sweeps on CUDA 13.
constexpr int kLibraryLimit = EigenSolver::library_limit;
constexpr int kDenseLimit = EigenSolver::jacobi_limit;

constexpr int kMaxSweeps = 100;
// Stored off-diagonal entries can be annihilated below this relative norm;
// this is an algorithm stop criterion, not a replacement for physical gates.
constexpr double kRelativeTolerance =
    8 * std::numeric_limits<double>::epsilon();

void check_solver(cusolverStatus_t status, const char* operation) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string("CUDA eigensolver ") + operation
                                 + " failed with status "
                                 + std::to_string(static_cast<int>(status)));
}

__global__ void pack_lower_kernel(const double* H, double* C, int n,
                                  int* status) {
    const int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij < n * n) {
        const int i = ij % n, j = ij / n;
        const double value = H[i >= j ? ij : j + i * n];
        C[ij] = isfinite(value) ? value : 0.;
        if (!isfinite(value))
            atomicExch(status + 1, n + 2);
    }
}

/// Each round rotates disjoint column pairs. One thread updates each
/// unordered 2x2 tile and its transpose, another updates each vector row.
/// Grid barriers protect the old diagonal during rotation construction
/// and separate consecutive rounds. Global scratch holds A and O(n) scalars.
__global__ void large_jacobi_kernel(const double* H, double* A, double* C,
                                    double* eig, int n, int* status) {
    auto grid = cooperative_groups::this_grid();
    using Reduce = cub::BlockReduce<double, kThreads>;
    __shared__ Reduce::TempStorage storage;
    int tid = grid.thread_rank(), stride = grid.size();
    int nn = n * n, leading = n;
    int padded = n + (n & 1), pairs = padded / 2;
    double* stats = A + nn;
    // Alternate rotation buffers so the previous round's eigenvectors
    // can advance while the next round's pivots are computed from A.
    double* rotations = stats + 3;
    if (!tid) {
        status[0] = status[1] = 0;
        stats[0] = stats[1] = stats[2] = 0;
    }
    grid.sync();
    double local_max = 0;
    for (int ij = tid; ij < nn; ij += stride) {
        const int i = ij % n, j = ij / n;
        const double value = H[i >= j ? ij : j + i * n];
        if (!isfinite(value))
            atomicExch(status, n + 2);
        else
            local_max = fmax(local_max, fabs(value));
    }
    const double maximum =
        Reduce(storage).Reduce(local_max, ::cuda::maximum<>{});
    if (!threadIdx.x)
        atomic_max_nonneg(stats, maximum);
    grid.sync();
    double scale = stats[0] == 0 ? 1 : stats[0];
    if (*status != 0)
        return;

    double local_norm2 = 0;
    for (int ij = tid; ij < nn; ij += stride) {
        const int i = ij % n, j = ij / n;
        const double value = H[i >= j ? ij : j + i * n] / scale;
        A[i + j * leading] = value;
        C[i + j * leading] = i == j ? 1 : 0;
        local_norm2 = fma(value, value, local_norm2);
    }
    const double norm2 = Reduce(storage).Sum(local_norm2);
    if (!threadIdx.x)
        atomicAdd(stats + 1, norm2);
    grid.sync();
    const double threshold2 =
        kRelativeTolerance * kRelativeTolerance * stats[1];
    // Leave tiny pivots in A for the full norm check. Even if every
    // off-diagonal entry were this small, their combined Frobenius norm
    // would be less than half the stopping threshold.
    const double pivot_floor = 0.5 * sqrt(threshold2) / n;
    bool done = false;
    for (int sweep = 0; sweep <= kMaxSweeps; ++sweep) {
        double off2 = 0;
        for (int ij = tid; ij < nn; ij += stride) {
            const int i = ij % n, j = ij / n;
            const double value = A[i + j * leading];
            if (!isfinite(value))
                atomicExch(status, n + 2);
            else if (i != j)
                off2 = fma(value, value, off2);
        }
        const double off_norm2 = Reduce(storage).Sum(off2);
        if (!threadIdx.x)
            atomicAdd(stats + 2, off_norm2);
        grid.sync();
        done = stats[2] <= threshold2;
        grid.sync();
        if (!tid)
            stats[2] = 0;
        if (*status != 0)
            return;
        if (done || sweep == kMaxSweeps)
            break;

        // Reserve whole warps for pivot construction. The last pass
        // drains the vector update before the convergence check.
        const int pivot_threads = min(((pairs + 31) / 32) * 32, stride - 32);
        for (int round = 0; round < padded; ++round) {
            if (tid >= pivot_threads && round > 0) {
                const double* cosine =
                    rotations + ((round - 1) & 1) * 3 * pairs;
                const double* sine = cosine + pairs;
                const int* left = reinterpret_cast<const int*>(sine + pairs);
                const int* right = left + pairs;
                // Rows are the fast dimension: adjacent lanes read/write adjacent
                // elements of the two eigenvector columns owned by this pair.
                for (int task = tid - pivot_threads; task < n * pairs;
                     task += stride - pivot_threads) {
                    const int row = task % n, pair = task / n;
                    // An odd-order bye always has zero sine as well.
                    if (sine[pair] == 0)
                        continue;
                    const int i = left[pair], j = right[pair];
                    const double x = C[row + i * leading];
                    const double y = C[row + j * leading];
                    C[row + i * leading] =
                        fma(-sine[pair], y, cosine[pair] * x);
                    C[row + j * leading] = fma(sine[pair], x, cosine[pair] * y);
                }
            }
            double* cosine = rotations + (round & 1) * 3 * pairs;
            double* sine = cosine + pairs;
            int* left = reinterpret_cast<int*>(sine + pairs);
            int* right = left + pairs;
            if (tid < pivot_threads && round < padded - 1) {
                for (int pair = tid; pair < pairs; pair += pivot_threads) {
                    const int i =
                        pair == 0 ? padded - 1 : (round + pair) % (padded - 1);
                    const int j =
                        pair == 0 ? round
                                  : (round - pair + padded - 1) % (padded - 1);
                    left[pair] = i;
                    right[pair] = j;
                    double t = 0, c = 1, s = 0;
                    if (i < n && j < n) {
                        const double b = A[i + j * leading];
                        if (fabs(b) > pivot_floor) {
                            const double delta =
                                0.5 * (A[j + j * leading] - A[i + i * leading]);
                            t = b / (delta + copysign(hypot(delta, b), delta));
                            c = 1.0 / sqrt(::fma(t, t, 1.0));
                            s = t * c;
                            // These entries belong exclusively to this pivot.
                            A[i + i * leading] = fma(-t, b, A[i + i * leading]);
                            A[j + j * leading] = fma(t, b, A[j + j * leading]);
                            A[i + j * leading] = 0;
                            A[j + i * leading] = 0;
                        }
                    }
                    cosine[pair] = c;
                    sine[pair] = s;
                }
            }
            grid.sync();
            if (round == padded - 1)
                break;

            for (int task = tid; task < pairs * pairs; task += stride) {
                const int r = task / pairs, q = task % pairs;
                if (r >= q || (sine[r] == 0 && sine[q] == 0))
                    continue;
                const int i = left[r], j = right[r];
                const int k = left[q], l = right[q];
                const double a00 = i < n && k < n ? A[i + k * leading] : 0;
                const double a01 = i < n && l < n ? A[i + l * leading] : 0;
                const double a10 = j < n && k < n ? A[j + k * leading] : 0;
                const double a11 = j < n && l < n ? A[j + l * leading] : 0;
                const double cr = cosine[r], sr = sine[r];
                const double cq = cosine[q], sq = sine[q];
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
            grid.sync();
        }
    }
    if (!done) {
        if (tid == 0)
            *status = n + 1;
        return;
    }

    // Rank by (diagonal, original column). O(n^2) comparisons avoid
    // a separate sort dispatch and handle repeated eigenvalues.
    int* permutation = reinterpret_cast<int*>(rotations);
    for (int i = tid; i < n; i += stride) {
        const double x = A[i * (n + 1)];
        int rank = 0;
        for (int j = 0; j < n; ++j) {
            const double y = A[j * (n + 1)];
            rank += y < x || (y == x && j < i);
        }
        if (!isfinite(x * scale))
            atomicExch(status, n + 2);
        eig[rank] = x * scale;
        permutation[rank] = i;
    }
    grid.sync();
    for (int ij = tid; ij < nn; ij += stride)
        A[ij] = C[ij % n + n * permutation[ij / n]];
    grid.sync();
    for (int ij = tid; ij < nn; ij += stride)
        C[ij] = A[ij];
}
__global__ void retain_error(const int* info, int* first_error) {
    const int code = info[1] ? info[1] : info[0];
    if (code)
        atomicCAS(first_error, 0, code);
}

constexpr int kMaxPairs = (kDenseLimit + 1) / 2;
/// @brief A cooperative grid owns a cyclic Jacobi solve; all convergence is device-side.
///
/// A round contains disjoint coordinate pairs. Each unordered pair of pairs
/// has one owner that loads its old 2x2 block, applies both rotations and
/// writes it and its transpose. Those blocks never overlap, so no matrix
/// ping-pong is needed. Eigenvector tasks own one row and one column
/// pair. Barriers separate every round. CUB owns reductions and final sorting.
/// Each block replicates the small rotation table before any tile changes.
__global__ void cyclic_jacobi_kernel(const double* H, double* work, double* out,
                                     double* eig, int n, int* status,
                                     bool sorted) {
    using Reduce = cub::BlockReduce<double, kThreads>;
    using Sort = cub::BlockRadixSort<double, kThreads, 1, int>;
    __shared__ union {
        typename Reduce::TempStorage reduce;
        typename Sort::TempStorage sort;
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
    for (int ij = rank; ij < nn; ij += stride) {
        const int i = ij % n, j = ij / n;
        const double value = H[i >= j ? ij : j + i * n];
        if (!isfinite(value))
            atomicExch(status, n + 2);
        else
            local_max = fmax(local_max, fabs(value));
    }
    const double maximum = reduce_grid(local_max, ::cuda::maximum<>{});
    if (tid == 0)
        scale = maximum == 0 ? 1 : maximum;
    __syncthreads();
    if (*status != 0)
        return;

    const auto add = [](double a, double b) { return a + b; };
    double local_norm2 = 0;
    for (int ij = rank; ij < nn; ij += stride) {
        const int i = ij % n, j = ij / n;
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
    for (int sweep = 0; sweep <= kMaxSweeps; ++sweep) {
        double off2 = 0;
        for (int ij = rank; ij < nn; ij += stride) {
            const int i = ij % n, j = ij / n;
            const double value = A[i + j * leading];
            if (!isfinite(value))
                atomicExch(status, n + 2);
            else if (i != j)
                off2 = fma(value, value, off2);
        }
        const double off_norm2 = reduce_grid(off2, add);
        if (tid == 0)
            done = off_norm2 <= threshold2;
        __syncthreads();
        if (*status != 0)
            return;
        if (done || sweep == kMaxSweeps)
            break;

        for (int round = 0; round < padded - 1; ++round) {
            if (tid < pairs) {
                const int i =
                    tid == 0 ? padded - 1 : (round + tid) % (padded - 1);
                const int j = tid == 0
                                  ? round
                                  : (round - tid + padded - 1) % (padded - 1);
                left[tid] = i;
                right[tid] = j;
                double t = 0, c = 1, s = 0;
                if (i < n && j < n) {
                    const double b = A[i + j * leading];
                    if (b != 0) {
                        const double delta =
                            0.5 * (A[j + j * leading] - A[i + i * leading]);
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

            for (int task = rank; task < pairs * pairs; task += stride) {
                const int r = task / pairs, q = task % pairs;
                if (r > q)
                    continue;
                const int i = left[r], j = right[r];
                const int k = left[q], l = right[q];
                if (r == q) {
                    if (i < n && j < n) {
                        const double b = A[i + j * leading];
                        A[i + i * leading] =
                            fma(-tangent[r], b, A[i + i * leading]);
                        A[j + j * leading] =
                            fma(tangent[r], b, A[j + j * leading]);
                        A[i + j * leading] = 0;
                        A[j + i * leading] = 0;
                    }
                    continue;
                }
                const double a00 = i < n && k < n ? A[i + k * leading] : 0;
                const double a01 = i < n && l < n ? A[i + l * leading] : 0;
                const double a10 = j < n && k < n ? A[j + k * leading] : 0;
                const double a11 = j < n && l < n ? A[j + l * leading] : 0;
                const double cr = cosine[r], sr = sine[r];
                const double cq = cosine[q], sq = sine[q];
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
            for (int task = rank; task < n * pairs; task += stride) {
                const int row = task % n, pair = task / n;
                const int i = left[pair], j = right[pair];
                const double x = i < n ? C[row + i * leading] : 0;
                const double y = j < n ? C[row + j * leading] : 0;
                if (i < n)
                    C[row + i * leading] =
                        fma(-sine[pair], y, cosine[pair] * x);
                if (j < n)
                    C[row + j * leading] = fma(sine[pair], x, cosine[pair] * y);
            }
            grid.sync();
        }
    }
    if (!done) {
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
    if (!sorted) {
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
    for (int ij = rank; ij < nn; ij += stride) {
        const int row = ij % n, col = ij / n;
        A[row + col * leading] = C[row + permutation[col] * leading];
    }
    grid.sync();
    for (int ij = rank; ij < nn; ij += stride)
        out[ij] = A[ij % n + (ij / n) * leading];
}
} // namespace

int EigenSolver::jacobi_blocks(int n) {
    int device = 0, per_sm = 0;
    cudaDeviceProp props{};
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, cyclic_jacobi_kernel, kThreads, 0));
    const int tiles = (n * n + kThreads - 1) / kThreads;
    const int blocks =
        std::min({tiles, props.multiProcessorCount * per_sm, kThreads});
    if (!props.cooperativeLaunch || blocks < 2)
        throw std::runtime_error(
            "CUDA SCF Jacobi requires a cooperative multi-block grid");
    return blocks;
}
void EigenSolver::launch_jacobi(int n, const double* matrix, double* vectors,
                                double* values, cudaStream_t stream, int blocks,
                                double* work, int* status, bool sorted) {
    void* args[] = {&matrix, &work, &vectors, &values, &n, &status, &sorted};
#ifdef ATV_GPU_HIP
    ATV_CUDA_CHECK(hipLaunchCooperativeKernel(
        reinterpret_cast<void*>(cyclic_jacobi_kernel), blocks, kThreads, args,
        0, stream));
#else
    ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(cyclic_jacobi_kernel, blocks,
                                               kThreads, args, 0, stream));
#endif
}

void EigenSolver::build(int n, double* vectors, double* values,
                        cudaStream_t stream, bool allow_readback) {
    if (n_)
        throw std::logic_error("CUDA eigensolver: build called twice");
    if (n <= 0 || n > std::numeric_limits<int>::max() / n)
        throw std::invalid_argument("CUDA eigensolver: invalid matrix order");
    if (!vectors || !values)
        throw std::invalid_argument(
            "CUDA eigensolver: missing C/eig workspace");
    n_ = n;
    try {
        if (n_ <= kLibraryLimit || (allow_readback && n_ > kDenseLimit)) {
            cusolverDnHandle_t handle = nullptr;
            check_solver(cusolverDnCreate(&handle), "cusolverDnCreate");
            cusolver_handle_ = handle;
            check_solver(cusolverDnSetStream(handle, stream),
                         "cusolverDnSetStream");
            if (n_ <= kLibraryLimit) {
                syevjInfo_t params = nullptr;
                check_solver(cusolverDnCreateSyevjInfo(&params),
                             "cusolverDnCreateSyevjInfo");
                jacobi_params_ = params;
                check_solver(cusolverDnXsyevjSetTolerance(params, 1e-14),
                             "cusolverDnXsyevjSetTolerance");
                check_solver(cusolverDnXsyevjSetMaxSweeps(params, kMaxSweeps),
                             "cusolverDnXsyevjSetMaxSweeps");
                check_solver(cusolverDnXsyevjSetSortEig(params, 1),
                             "cusolverDnXsyevjSetSortEig");
                check_solver(cusolverDnDsyevjBatched_bufferSize(
                                 handle, CUSOLVER_EIG_MODE_VECTOR,
                                 CUBLAS_FILL_MODE_LOWER, n_, vectors, n_,
                                 values, &library_work_elements_, params, 1),
                             "cusolverDnDsyevjBatched_bufferSize");
            } else {
                // Preserve the generic synthetic helper's original dimension
                // contract. Molecular HF rejects n^4 overflow upstream and
                // cannot enter this legacy library norm-readback path.
                check_solver(cusolverDnDsyevd_bufferSize(
                                 handle, CUSOLVER_EIG_MODE_VECTOR,
                                 CUBLAS_FILL_MODE_LOWER, n_, vectors, n_,
                                 values, &library_work_elements_),
                             "cusolverDnDsyevd_bufferSize");
            }
            device_work_bytes_ =
                static_cast<std::size_t>(library_work_elements_)
                * sizeof(double);
        } else if (n_ <= kDenseLimit) {
            blocks_ = jacobi_blocks(n_);
            device_work_bytes_ = (n_ * n_ + blocks_) * sizeof(double);
        } else {
            int device, sms, resident;
            ATV_CUDA_CHECK(cudaGetDevice(&device));
            ATV_CUDA_CHECK(cudaDeviceGetAttribute(
                &sms, cudaDevAttrMultiProcessorCount, device));
            ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &resident, large_jacobi_kernel, kThreads, 0));
            blocks_ = std::min(sms * resident,
                               grid_size(n_ * ((n_ + 1) / 2), kThreads));
            device_work_bytes_ =
                (static_cast<size_t>(n_) * n_ + 3 + 6 * ((n_ + 1) / 2))
                * sizeof(double);
        }
        if (device_work_bytes_ > 0)
            ATV_CUDA_CHECK(
                ATV::cuda::device_malloc(&d_work_, device_work_bytes_));
    } catch (...) {
        destroy();
        throw;
    }
}

void EigenSolver::launch(int n, const double* matrix, double* vectors,
                         double* values, cudaStream_t stream, int* status,
                         int* first_error) {
    if (!n_ || !status || n != n_ || !matrix || !vectors || !values)
        throw std::logic_error(
            "CUDA eigensolver: missing or changed workspace");
    if (cusolver_handle_) {
        auto handle = static_cast<cusolverDnHandle_t>(cusolver_handle_);
        check_solver(cusolverDnSetStream(handle, stream),
                     "cusolverDnSetStream");
        ATV_CUDA_CHECK(cudaMemsetAsync(status, 0, 2 * sizeof(int), stream));
        pack_lower_kernel<<<(n_ * n_ - 1) / kThreads + 1, kThreads, 0,
                            stream>>>(matrix, vectors, n_, status);
        ATV_CUDA_CHECK(cudaGetLastError());
        if (n_ <= kLibraryLimit) {
            auto params = static_cast<syevjInfo_t>(jacobi_params_);
            check_solver(cusolverDnDsyevjBatched(
                             handle, CUSOLVER_EIG_MODE_VECTOR,
                             CUBLAS_FILL_MODE_LOWER, n_, vectors, n_, values,
                             static_cast<double*>(d_work_),
                             library_work_elements_, status, params, 1),
                         "cusolverDnDsyevjBatched");
        } else {
            check_solver(cusolverDnDsyevd(handle, CUSOLVER_EIG_MODE_VECTOR,
                                          CUBLAS_FILL_MODE_LOWER, n_, vectors,
                                          n_, values,
                                          static_cast<double*>(d_work_),
                                          library_work_elements_, status),
                         "cusolverDnDsyevd");
        }
    } else if (n_ <= kDenseLimit) {
        launch_jacobi(n, matrix, vectors, values, stream, blocks_,
                      static_cast<double*>(d_work_), status, true);
    } else {
        void* args[] = {&matrix, &d_work_, &vectors, &values, &n, &status};
#ifdef ATV_GPU_HIP
        ATV_CUDA_CHECK(hipLaunchCooperativeKernel(
            reinterpret_cast<void*>(large_jacobi_kernel), blocks_, kThreads,
            args, 0, stream));
#else
        ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(large_jacobi_kernel, blocks_,
                                                   kThreads, args, 0, stream));
#endif
    }
    if (first_error) {
        retain_error<<<1, 1, 0, stream>>>(status, first_error);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void EigenSolver::destroy() {
    if (jacobi_params_)
        cusolverDnDestroySyevjInfo(static_cast<syevjInfo_t>(jacobi_params_));
    jacobi_params_ = nullptr;
    if (cusolver_handle_)
        cusolverDnDestroy(static_cast<cusolverDnHandle_t>(cusolver_handle_));
    cusolver_handle_ = nullptr;
    if (d_work_)
        cudaFree(d_work_);
    d_work_ = nullptr;
    device_work_bytes_ = 0;
    blocks_ = 0;
    library_work_elements_ = 0;
    n_ = 0;
}

} // namespace linalg
} // namespace cuda
} // namespace ATV
