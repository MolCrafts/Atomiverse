#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/rpa_device.cuh"
#include "atomiverse/cuda/scf/rpa.cuh"
#include <algorithm>
#include <cmath>
#include <cub/device/device_reduce.cuh>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <stdexcept>
#include <string>
#include <thrust/iterator/transform_iterator.h>

namespace ATV::cuda::scf {
cpu::scf::DirectRPAResult DirectRPA<RHF>::run() const {
    const auto& ws = mf_.reference_();
    return internal::direct_rpa(ws, mf_.energy());
}

namespace internal {
namespace {
// Retain the low bits of the two extensive sums before their subtraction.
// TwoSum works for either operand order in CUB's parallel reduction tree.
struct Partial {
    double hi, lo;
};
struct Lift {
    __host__ __device__ Partial operator()(double x) const { return {x, 0}; }
};
struct Combine {
    __host__ __device__ Partial operator()(Partial a, Partial b) const {
        const double sum = a.hi + b.hi;
        const double z = sum - a.hi;
        const double remainder = (a.hi - (sum - z)) + (b.hi - z);
        return {sum, (a.lo + b.lo) + remainder};
    }
};

struct Scratch {
    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    double *data{}, *work{};
    int* status{};
    ~Scratch() {
        cudaFree(data);
        cudaFree(work);
        cudaFree(status);
        if (solver)
            cusolverDnDestroy(solver);
        if (blas)
            cublasDestroy(blas);
    }
};

void check(int code, const char* op) {
    if (code)
        throw std::runtime_error(std::string("Direct RPA ") + op
                                 + " failed: " + std::to_string(code));
}

// Match OrbitalHessian::direct_rpa floors for gaps [Ha] and squared roots [Ha²].
__global__ void gaps(const double* eps, int o, int v, double* d, int* error) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= o * v)
        return;
    int i = o <= v ? p % o : p / v;
    int a = o <= v ? p / o : p % v;
    double gap = eps[o + a] - eps[i];
    if (!isfinite(gap) || gap <= 1e-10) {
        atomicExch(error, 1);
        gap = 0;
    }
    d[p] = gap;
}

__global__ void casida(double* k, const double* d, int m, double* diag,
                       int* error) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int q = blockIdx.y * blockDim.y + threadIdx.y;
    if (p >= m || q > p)
        return;
    double& cell = k[p + size_t(m) * q];
    if (p == q)
        diag[p] = d[p] + 2 * cell;
    double value =
        sqrt(d[p]) * (4.0 * cell + (p == q ? d[p] : 0.0)) * sqrt(d[q]);
    if (!isfinite(value)) {
        atomicExch(error, 1);
        value = 0;
    }
    cell = value;
}

__global__ void roots(double* w, int m, int* error) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= m)
        return;
    if (!isfinite(w[p]) || w[p] <= 1e-10)
        atomicExch(error, 1);
    w[p] = sqrt(w[p]);
}
} // namespace

cpu::scf::DirectRPAResult direct_rpa(const SCFWorkspace& ws, double energy) {
    const int n = ws.n, o = ws.n_occ;
    if (o < 1 || o >= n)
        throw std::invalid_argument(
            "Direct RPA requires occupied and virtual orbitals");
    // n³ must fit cuBLAS int dimensions. This also bounds all size_t byte counts.
    if (n > 1290)
        throw std::length_error("Direct RPA exceeds dense GEMM dimensions");
    const int v = n - o, m = o * v, n2 = n * n, n3 = n2 * n;
    const int x = std::min(o, v), y = n - x;
    const double *cx = ws.C + (o <= v ? 0 : n * o),
                 *cy = ws.C + (o <= v ? n * o : 0);
    Scratch s;
    check(cublasCreate(&s.blas), "cublasCreate");
    check(cusolverDnCreate(&s.solver), "cusolverDnCreate");
    const size_t first = size_t(x) * n3, second = size_t(m) * n2;
    const size_t count = first + second + 3 * m + 4;
    size_t free, total;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    if (count * sizeof(double) > free)
        throw std::length_error("Direct RPA exceeds available device memory");
    ATV_CUDA_CHECK(device_malloc(&s.data, count * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&s.status, 2 * sizeof(int)));
    double *a = s.data, *b = a + first, *d = b + second, *diag = d + m,
           *w = diag + m;
    auto* sums = reinterpret_cast<Partial*>(w + m);
    int lwork = 0;
    constexpr auto mode = CUSOLVER_EIG_MODE_NOVECTOR;
    constexpr auto lower = CUBLAS_FILL_MODE_LOWER;
    check(
        cusolverDnDsyevd_bufferSize(s.solver, mode, lower, m, b, m, w, &lwork),
        "Dsyevd workspace");
    size_t bytes = 0;
    auto reduce = [&](void* temp, double* source, Partial* dest) {
        ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(
            temp, bytes, thrust::make_transform_iterator(source, Lift{}), dest,
            m, Combine{}, Partial{}));
    };
    reduce(nullptr, diag, sums);
    if (lwork < 1)
        throw std::length_error("Direct RPA invalid solver workspace");
    ATV_CUDA_CHECK(device_malloc(
        &s.work, std::max(bytes, size_t(lwork) * sizeof(double))));
    ATV_CUDA_CHECK(cudaMemsetAsync(s.status, 0, 2 * sizeof(int)));
    // First index contiguous. Contract the smaller subspace first in each pair.
    // [x,n,n,n] -> [x,y,n,n] -> [m,x,n] -> [m,m], alternating two buffers.
    constexpr auto N = CUBLAS_OP_N;
    const double one = 1, zero = 0;
    check(cublasDgemm(s.blas, CUBLAS_OP_T, N, x, n3, n, &one, cx, n, ws.ERI, n,
                      &zero, a, x),
          "mu");
    check(cublasDgemmStridedBatched(s.blas, N, N, x, y, n, &one, a, x, x * n,
                                    cy, n, 0, &zero, b, x, m, n2),
          "nu");
    check(cublasDgemmStridedBatched(s.blas, N, N, m, x, n, &one, b, m, m * n,
                                    cx, n, 0, &zero, a, m, m * x, n),
          "lambda");
    check(cublasDgemm(s.blas, N, N, m * x, y, n, &one, a, m * x, cy, n, &zero,
                      b, m * x),
          "sigma");
    gaps<<<(m + 255) / 256, 256>>>(ws.eig, o, v, d, s.status);
    casida<<<dim3((m + 31) / 32, (m + 7) / 8), dim3(32, 8)>>>(b, d, m, diag,
                                                              s.status);
    ATV_CUDA_CHECK(cudaGetLastError());
    check(cusolverDnDsyevd(s.solver, mode, lower, m, b, m, w, s.work, lwork,
                           s.status + 1),
          "Dsyevd");
    roots<<<(m + 255) / 256, 256>>>(w, m, s.status);
    ATV_CUDA_CHECK(cudaGetLastError());
    reduce(s.work, diag, sums);
    reduce(s.work, w, sums + 1);
    int status[2];
    ATV_CUDA_CHECK(
        cudaMemcpy(status, s.status, sizeof(status), cudaMemcpyDeviceToHost));
    check(status[1], "Dsyevd info");
    if (status[0])
        throw std::runtime_error("Direct RPA nonfinite or unstable response");
    Partial host[2];
    ATV_CUDA_CHECK(
        cudaMemcpy(host, sums, sizeof(host), cudaMemcpyDeviceToHost));
    cpu::scf::DirectRPAResult out;
    out.tr_A = host[0].hi + host[0].lo;
    const double sum = host[1].hi + host[1].lo;
    out.e_corr = 0.5 * (sum - out.tr_A);
    out.e_tot = energy + out.e_corr;
    if (!std::isfinite(out.e_tot))
        throw std::runtime_error("Direct RPA nonfinite energy");
    out.omega_ha.resize(m);
    ATV_CUDA_CHECK(cudaMemcpy(out.omega_ha.data(), w, m * sizeof(double),
                              cudaMemcpyDeviceToHost));
    return out;
}
} // namespace internal
} // namespace ATV::cuda::scf
