/// @file cuda/linalg/eigen_solver.cu
/// @brief Eigensolver workspace, library dispatch and large-matrix Jacobi.

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/linalg/eigen_solver.cuh"

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "internal/eigen_solver_constants.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cooperative_groups.h>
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
using internal::kMaxSweeps;
using internal::kRelativeTolerance;
using internal::kThreads;

namespace {
// Above one warp, batched syevj downloads the off-diagonal norm and
// synchronizes the stream between sweeps on CUDA 13.
constexpr int kLibraryLimit = EigenSolver::library_limit;
constexpr int kDenseLimit = EigenSolver::jacobi_limit;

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

// Pair nearby columns first, then play a round-robin tournament between
// groups. Padding adds only byes and keeps the number of groups even.
constexpr int kGroup = 16;
constexpr int kGroupPair = 2 * kGroup;
__host__ __device__ constexpr int padded_order(int n) {
    return (n + kGroupPair - 1) / kGroupPair * kGroupPair;
}

/// Each round rotates disjoint column pairs. One thread updates each
/// unordered 2x2 tile and its transpose, another updates each vector row.
/// Grid barriers protect the old diagonal during rotation construction
/// and separate consecutive rounds. Global scratch holds A and O(n) scalars.
__global__ void large_jacobi_kernel(const double* H, double* A, double* C,
                                    double* eig, int n, int* status,
                                    const int* predicate) {
    if (predicate && !*predicate) {
        if (!blockIdx.x && !threadIdx.x)
            status[0] = status[1] = 0;
        return;
    }
    auto grid = cooperative_groups::this_grid();
    using Reduce = cub::BlockReduce<double, kThreads>;
    __shared__ Reduce::TempStorage storage;
    int tid = grid.thread_rank(), stride = grid.size();
    int nn = n * n, leading = n;
    const int padded = padded_order(n);
    const int pairs = padded / 2, groups = padded / kGroup;
    double* stats = A + nn;
    double* cosine = stats + 3;
    double* sine = cosine + pairs;
    double* tangent = sine + pairs;
    int* left = reinterpret_cast<int*>(tangent + pairs);
    int* right = left + pairs;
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

        for (int round = 0; round < padded - 1; ++round) {
            for (int pair = tid; pair < pairs; pair += stride) {
                int i, j;
                if (round < kGroup - 1) {
                    // For each nonzero XOR mask, insert a zero at its
                    // highest bit to enumerate one endpoint of every pair.
                    const int mask = round + 1;
                    const int bit = 1 << (31 - __clz(mask));
                    i = pair + (pair & -bit);
                    j = i ^ mask;
                } else {
                    // Each matched group pair sees every XOR offset once,
                    // so every cross-group pivot occurs once per sweep.
                    const int step = round - (kGroup - 1);
                    const int turn = step / kGroup, slot = pair / kGroup;
                    const int a =
                        slot == 0 ? groups - 1 : (turn + slot) % (groups - 1);
                    const int b = (turn + groups - 1 - slot) % (groups - 1);
                    i = a * kGroup + pair % kGroup;
                    j = b * kGroup + ((pair ^ step) % kGroup);
                }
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
                    }
                }
                tangent[pair] = t;
                cosine[pair] = c;
                sine[pair] = s;
            }
            grid.sync();

            // Each warp spans several adjacent pairs in both dimensions,
            // coalescing stores to the tile and its transpose. Enumerate only
            // upper-triangular tiles, including the partial final column.
            constexpr int side = 8;
            const int tiles = (pairs + side - 1) / side;
            const int tasks = tiles * (tiles + 1) / 2 * side * side;
            for (int task = tid; task < tasks; task += stride) {
                const int tile = task / (side * side);
                const int col = static_cast<int>(sqrt(2. * tile + 0.25) - 0.5);
                const int row = tile - col * (col + 1) / 2;
                const int r = row * side + task % side;
                const int q = col * side + task / side % side;
                if (r > q || q >= pairs || (sine[r] == 0 && sine[q] == 0))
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
            for (int task = tid; task < n * pairs; task += stride) {
                const int row = task % n, pair = task / n;
                // An odd-order bye always has zero sine as well.
                if (sine[pair] == 0)
                    continue;
                const int i = left[pair], j = right[pair];
                const double x = C[row + i * leading];
                const double y = C[row + j * leading];
                C[row + i * leading] = fma(-sine[pair], y, cosine[pair] * x);
                C[row + j * leading] = fma(sine[pair], x, cosine[pair] * y);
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
    int* permutation = left;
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

} // namespace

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
                (static_cast<size_t>(n_) * n_ + 3 + 2 * padded_order(n_))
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
                         int* first_error, const int* predicate) {
    if (predicate && (cusolver_handle_ || n_ <= kDenseLimit))
        throw std::logic_error(
            "CUDA eigensolver: predicate requires large resident solve");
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
        void* args[] = {&matrix, &d_work_, &vectors,  &values,
                        &n,      &status,  &predicate};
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
