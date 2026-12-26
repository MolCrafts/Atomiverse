#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/device_integrals.cuh"
#include "atomiverse/cuda/scf/internal/polar_response.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/cub.cuh>
#include <atomiverse/cuda/device/compat/thrust/iterator/counting_iterator.h>
#include <atomiverse/cuda/device/compat/thrust/iterator/transform_iterator.h>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::scf::internal {
namespace {
void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("CUDA CPHF: cuBLAS failure");
}
void check_solver(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("CUDA CPHF: cuSOLVER failure");
}

// tile[p,a,q] = (i p | a q), p and q span all orbitals. Each occupied
// tile writes its disjoint columns of the singlet Hessian, i fastest.
__global__ void assemble(double* h, const double* tile, const double* eps,
                         int i, int no, int nv) {
    i += blockIdx.z;
    tile += blockIdx.z * (no + nv) * nv * (no + nv);
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int a = blockIdx.y * blockDim.y + threadIdx.y;
    int m = no * nv, n = no + nv;
    if (q >= m || a >= nv)
        return;
    int j = q % no, b = q / no, p = i + a * no;
    // H is symmetric. Store the panel as columns for contiguous warp writes.
    h[q + m * p] = 4 * tile[no + a + n * (b + nv * j)]
                   - tile[j + n * (a + nv * (no + b))]
                   - tile[no + b + n * (a + nv * j)]
                   + (p == q ? eps[no + a] - eps[i] : 0.);
}

// Bound the two transform buffers independently of the occupied count.
constexpr int panel_width = 8;
constexpr int columns_per_tile = 16;

__global__ void row_sums(const double* h, double* sums, int m) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m)
        return;
    double sum = 0;
    int start = blockIdx.y * columns_per_tile;
    for (int j = start; j < start + columns_per_tile && j < m; ++j)
        sum += fabs(h[row + j * m]);
    atomicAdd(sums + row, sum);
}

struct Norms {
    double h, b, u, r;
};
struct RowNorms {
    const double *h, *b, *u, *r;
    int m;
    __host__ __device__ double sum(const double* x, int row, int cols) const {
        double s = 0;
        for (int k = 0; k < cols; ++k)
            s += fabs(x[row + k * m]);
        return s == s ? s : INFINITY;
    }
    __host__ __device__ Norms operator()(int row) const {
        return {h[row] == h[row] ? h[row] : INFINITY, sum(b, row, 3),
                sum(u, row, 3), sum(r, row, 3)};
    }
};
struct MaxNorms {
    __host__ __device__ Norms operator()(Norms a, Norms b) const {
        return {fmax(a.h, b.h), fmax(a.b, b.b), fmax(a.u, b.u), fmax(a.r, b.r)};
    }
};
using Rows =
    thrust::transform_iterator<RowNorms, thrust::counting_iterator<int>>;

// Split each of the nine dot products across the occupied-virtual space.
constexpr int threads = 128;
__global__ void contract(const double* rhs, const double* u, int m,
                         double* tensor) {
    using Reduce = cub::BlockReduce<double, threads>;
    __shared__ typename Reduce::TempStorage storage;
    const int k = blockIdx.x * threads + threadIdx.x;
    const int d = blockIdx.y;
    const double product =
        k < m ? rhs[k + (d / 3) * m] * u[k + (d % 3) * m] : 0.;
    const double sum = Reduce(storage).Sum(product);
    if (threadIdx.x == 0)
        atomicAdd(tensor + d, 4. * sum);
}

__global__ void diagnostics(double* tensor, double* asymmetry) {
    double err = 0;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b <= a; ++b) {
            double x = tensor[3 * a + b], y = tensor[3 * b + a];
            if (!isfinite(x) || !isfinite(y))
                err = INFINITY;
            err = fmax(err, fabs(x - y));
            tensor[3 * a + b] = tensor[3 * b + a] = 0.5 * x + 0.5 * y;
        }
    *asymmetry = err;
}
} // namespace

struct PolarResponse::Packet {
    double tensor[9], asymmetry, energy;
    Norms norms;
    int factor_info, solve_info;
};

PolarResponse::~PolarResponse() {
    if (solver_)
        cusolverDnDestroy(solver_);
    if (blas_)
        cublasDestroy(blas_);
    if (host_)
        cudaFreeHost(host_);
    if (packet_)
        cudaFree(packet_);
    if (scratch_)
        cudaFree(scratch_);
    if (pivots_)
        cudaFree(pivots_);
    if (work_)
        cudaFree(work_);
    if (dipoles)
        cudaFree(dipoles);
}

void PolarResponse::build(int n, int no, int ncart, cudaStream_t stream) {
    // RHFFockDevice has checked n <= ncart and ncart^4 <= INT_MAX.
    if (no <= 0 || no >= n)
        throw std::invalid_argument(
            "CUDA CPHF requires occupied and virtual orbitals");
    int m = no * (n - no);
    const std::size_t panel =
        std::max(n * n * n * std::min(no, panel_width), 3 * n * ncart);
    const std::size_t m2 = m * m;
    ATV_CUDA_CHECK(
        device_malloc(&dipoles, (3 * ncart * ncart + 2 * panel + 2 * m2 + 9 * m)
                                    * sizeof(double)));
    first_ = dipoles + 3 * ncart * ncart;
    second_ = first_ + panel;
    h_ = second_ + panel;
    lu_ = h_ + m2;
    rhs_ = lu_ + m2;
    u_ = rhs_ + 3 * m;
    residual_ = u_ + 3 * m;
    ATV_CUDA_CHECK(device_malloc(&packet_, sizeof(Packet)));
    ATV_CUDA_CHECK(cudaMallocHost(&host_, sizeof(Packet)));
    ATV_CUDA_CHECK(device_malloc(&pivots_, m * sizeof(int)));
    check_blas(cublasCreate(&blas_));
    check_blas(cublasSetStream(blas_, stream));
    check_solver(cusolverDnCreate(&solver_));
    check_solver(cusolverDnSetStream(solver_, stream));
    int count = 0;
    check_solver(cusolverDnDgetrf_bufferSize(solver_, m, m, lu_, m, &count));
    ATV_CUDA_CHECK(device_malloc(&work_, count * sizeof(double)));
    Rows rows(thrust::counting_iterator<int>(0),
              RowNorms{first_, rhs_, u_, residual_, m});
    ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(nullptr, bytes_, rows,
                                             &packet_->norms, m, MaxNorms{},
                                             Norms{}, stream));
    ATV_CUDA_CHECK(device_malloc(&scratch_, bytes_));
}

void PolarResponse::prepare_moments(const SCFWorkspace& ws,
                                    cudaStream_t stream) {
    // The n^3 transform buffer can hold n_shells + 1 offsets (n >= 2).
    auto* starts = reinterpret_cast<int*>(first_);
    ATV_CUDA_CHECK(cudaMemcpyAsync(starts, offsets.data(),
                                   offsets.size() * sizeof(int),
                                   cudaMemcpyHostToDevice, stream));
    auto cart = ws;
    cart.n = ws.n_cart;
    launch_position_integrals(dipoles, cart, starts, stream);
    ATV_CUDA_CHECK(cudaGetLastError());
    if (ws.d_c2s) {
        // Consume all Cartesian planes before compacting the result in place.
        const int n = ws.n, nc = ws.n_cart;
        const double one = 1, zero = 0;
        check_blas(cublasDgemmStridedBatched(
            blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, nc, nc, &one, ws.d_c2s, nc, 0,
            dipoles, nc, nc * nc, &zero, first_, n, n * nc, 3));
        check_blas(cublasDgemmStridedBatched(
            blas_, CUBLAS_OP_N, CUBLAS_OP_N, n, n, nc, &one, first_, n, n * nc,
            ws.d_c2s, nc, 0, &zero, dipoles, n, n * n, 3));
    }
    for (int d = 0; d < 3; ++d) {
        const double shift = -origin[d];
        check_blas(cublasDaxpy(blas_, ws.n * ws.n, &shift, ws.S, 1,
                               dipoles + d * ws.n * ws.n, 1));
    }
}

double* PolarResponse::tensor() const { return host_->tensor; }

double PolarResponse::retrieve(const SCFWorkspace& ws, cuda::Frame& frame,
                               cudaStream_t stream) {
    int n = ws.n, no = ws.n_occ, nv = n - no, m = no * nv, n2 = n * n;
    const double* cv = ws.C + n * no;
    const double one = 1, zero = 0, minus = -1;
    // Store -B as (R Co)^T Cv so i is contiguous. Reuse the tile
    // buffer for the three n x no intermediates (3*no <= n^2).
    check_blas(cublasDgemmStridedBatched(blas_, CUBLAS_OP_N, CUBLAS_OP_N, n, no,
                                         n, &one, dipoles, n, n2, ws.C, n, 0,
                                         &zero, first_, n, n * no, 3));
    check_blas(cublasDgemmStridedBatched(blas_, CUBLAS_OP_T, CUBLAS_OP_N, no,
                                         nv, n, &minus, first_, n, n * no, cv,
                                         n, 0, &zero, rhs_, no, m, 3));
    for (int i = 0; i < no; i += panel_width) {
        const int count = std::min(panel_width, no - i);
        // (mu nu | rho sigma) -> (i nu | rho sigma), with i outermost.
        check_blas(cublasDgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n2 * n, count,
                               n, &one, ws.ERI, n, ws.C + i * n, n, &zero,
                               first_, n2 * n));
        check_blas(cublasDgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, n2 * count,
                               n, &one, ws.C, n, first_, n, &zero, second_, n));
        check_blas(cublasDgemmStridedBatched(
            blas_, CUBLAS_OP_N, CUBLAS_OP_N, n, nv, n, &one, second_, n, n2, cv,
            n, 0, &zero, first_, n, n * nv, n * count));
        check_blas(cublasDgemmStridedBatched(
            blas_, CUBLAS_OP_N, CUBLAS_OP_N, n * nv, n, n, &one, first_, n * nv,
            n2 * nv, ws.C, n, 0, &zero, second_, n * nv, n2 * nv, count));
        assemble<<<dim3((m + 31) / 32, (nv + 7) / 8, count), dim3(32, 8), 0,
                   stream>>>(h_, second_, ws.eig, i, no, nv);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    ATV_CUDA_CHECK(cudaMemcpyAsync(lu_, h_, m * m * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(u_, rhs_, 3 * m * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream));
    check_solver(cusolverDnDgetrf(solver_, m, m, lu_, m, work_, pivots_,
                                  &packet_->factor_info));
    check_solver(cusolverDnDgetrs(solver_, CUBLAS_OP_N, m, 3, lu_, m, pivots_,
                                  u_, m, &packet_->solve_info));
    ATV_CUDA_CHECK(
        cudaMemsetAsync(packet_->tensor, 0, sizeof(packet_->tensor), stream));
    contract<<<dim3((m + threads - 1) / threads, 9), threads, 0, stream>>>(
        rhs_, u_, m, packet_->tensor);
    ATV_CUDA_CHECK(cudaGetLastError());
    diagnostics<<<1, 1, 0, stream>>>(packet_->tensor, &packet_->asymmetry);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(residual_, rhs_, 3 * m * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream));
    check_blas(cublasDgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, m, 3, m, &one, h_,
                           m, u_, m, &minus, residual_, m));
    ATV_CUDA_CHECK(cudaMemsetAsync(first_, 0, m * sizeof(double), stream));
    row_sums<<<dim3((m + 127) / 128,
                    (m + columns_per_tile - 1) / columns_per_tile),
               128, 0, stream>>>(h_, first_, m);
    ATV_CUDA_CHECK(cudaGetLastError());
    Rows rows(thrust::counting_iterator<int>(0),
              RowNorms{first_, rhs_, u_, residual_, m});
    ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(scratch_, bytes_, rows,
                                             &packet_->norms, m, MaxNorms{},
                                             Norms{}, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(&packet_->energy, &frame.scalars->energy,
                                   sizeof(double), cudaMemcpyDeviceToDevice,
                                   stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_, packet_, sizeof(Packet),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (host_->factor_info || host_->solve_info)
        throw std::runtime_error("CUDA CPHF: LU solve failed");
    auto norms = host_->norms;
    double scale = norms.h * norms.u + norms.b;
    if (!std::isfinite(scale) || norms.r > 1e-11 * scale)
        throw std::runtime_error("CUDA CPHF: excessive residual");
    if (host_->asymmetry > 1e-10 || !std::isfinite(host_->energy))
        throw std::runtime_error("CUDA CPHF: nonfinite or asymmetric response");
    return host_->energy / units::kHartreeInEv;
}
} // namespace ATV::cuda::scf::internal
