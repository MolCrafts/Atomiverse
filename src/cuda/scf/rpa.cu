#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/rpa_device.cuh"
#include "atomiverse/cuda/scf/rpa.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/device/device_reduce.cuh>
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <thrust/iterator/transform_iterator.h>

namespace ATV::cuda::scf
{
cpu::scf::DirectRPAResult DirectRPA<RHF>::run() const
{
    const auto& ws = mf_.reference_();
    return internal::direct_rpa(ws, mf_.energy());
}

namespace internal
{
namespace
{
// Retain the low bits of the two extensive sums before their subtraction.
// TwoSum works for either operand order in CUB's parallel reduction tree.
struct Partial
{
    double hi, lo;
};
struct Lift
{
    __host__ __device__ Partial operator()(double x) const { return {x, 0}; }
};
struct Combine
{
    __host__ __device__ Partial operator()(Partial a, Partial b) const
    {
        const double sum = a.hi + b.hi;
        const double z = sum - a.hi;
        const double remainder = (a.hi - (sum - z)) + (b.hi - z);
        return {sum, (a.lo + b.lo) + remainder};
    }
};

struct Scratch
{
    cudaStream_t stream{};
    double* host{};
    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    double *data{}, *work{};
    int* status{};
    Scratch() = default;
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    ~Scratch()
    {
        cudaFree(data);
        cudaFree(work);
        cudaFree(status);
        if (host)
            cudaFreeHost(host);
        if (solver)
            cusolverDnDestroy(solver);
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

void check(int code, const char* op)
{
    if (code)
        throw std::runtime_error(std::string("Direct RPA ") + op + " failed: " + std::to_string(code));
}

__global__ void gaps(const double* eps, int o, int v, double* d, int* error)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= o * v)
        return;
    int i = o <= v ? p % o : p / v;
    int a = o <= v ? p / o : p % v;
    double gap = eps[o + a] - eps[i];
    if (!isfinite(gap) || gap <= cpu::scf::internal::kAmBFloor)
    {
        atomicExch(error, 1);
        gap = 0;
    }
    d[p] = gap;
    d[o * v + p] = sqrt(gap);
}

__global__ void casida(double* k, const double* d, int m, double* diag, int* error)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int q = blockIdx.y * blockDim.y + threadIdx.y;
    if (p >= m || q > p)
        return;
    double& cell = k[p + static_cast<size_t>(m) * q];
    if (p == q)
        diag[p] = d[p] + 2 * cell;
    double value = d[m + p] * (4.0 * cell + (p == q ? d[p] : 0.0)) * d[m + q];
    if (!isfinite(value))
    {
        atomicExch(error, 1);
        value = 0;
    }
    cell = value;
}

__global__ void roots(double* w, int m, int* error)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= m)
        return;
    if (error[1] || !isfinite(w[p]) || w[p] <= cpu::scf::internal::kOmega2Tol)
    {
        atomicExch(error, 1);
        w[p] = 0;
        return;
    }
    w[p] = sqrt(w[p]);
}
// Append trace, correlation and total energy to the ordered roots.
__global__ void publish(const Partial* sums, double energy, double* out, int* status)
{
    out[0] = sums[0].hi + sums[0].lo;
    out[1] = 0.5 * ((sums[1].hi + sums[1].lo) - out[0]);
    out[2] = energy + out[1];
    if (!isfinite(out[2]))
        status[0] = 1;
}
} // namespace

cpu::scf::DirectRPAResult direct_rpa(const SCFWorkspace& ws, double energy)
{
    const int n = ws.n;
    const int o = ws.n_occ;
    if (o < 1 || o >= n)
        throw std::invalid_argument("Direct RPA requires occupied and virtual orbitals");
    // n³ must fit cuBLAS int dimensions. This also bounds all size_t byte counts.
    if (n > 1290)
        throw std::length_error("Direct RPA exceeds dense GEMM dimensions");
    const int v = n - o;
    const int m = o * v;
    const int n2 = n * n;
    const int n3 = n2 * n;
    const int x = std::min(o, v);
    const int y = n - x;
    const double* cx = ws.C + (o <= v ? 0 : n * o);
    const double* cy = ws.C + (o <= v ? n * o : 0);
    Scratch s;
    ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
    check(cublasCreate(&s.blas), "cublasCreate");
    check(cusolverDnCreate(&s.solver), "cusolverDnCreate");
    check(cublasSetStream(s.blas, s.stream), "cublasSetStream");
    check(cusolverDnSetStream(s.solver, s.stream), "cusolverDnSetStream");
    // Bound the AO intermediates by tiling sigma. Reuse the first buffer
    // for K once all [m,x,sigma] columns have been contracted.
    const size_t square = static_cast<size_t>(m) * m;
    const size_t slab = static_cast<size_t>(x) * n2;
    const size_t capacity = std::max(square, static_cast<size_t>(256) * 1024 * 1024 / sizeof(double));
    const int tile = static_cast<int>(std::min<size_t>(n, std::max<size_t>(2, capacity / slab)));
    const size_t first = std::max(square, slab * tile);
    const size_t second = static_cast<size_t>(m) * n * tile;
    const size_t third = static_cast<size_t>(m) * x * n;
    const size_t count = first + second + third + 4 * m + 7;
    size_t free = 0;
    size_t total = 0;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    if (count * sizeof(double) > free)
        throw std::length_error("Direct RPA exceeds available device memory");
    ATV_CUDA_CHECK(device_malloc(&s.data, count * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&s.status, 2 * sizeof(int)));
    double* a = s.data;
    double* b = a + first;
    double* c = b + second;
    double* d = c + third;
    double* diag = d + 2 * m;
    double* w = diag + m;
    auto* sums = reinterpret_cast<Partial*>(w + m + 3);
    const size_t output_bytes = (m + 3) * sizeof(double);
    ATV_CUDA_CHECK(cudaMallocHost(&s.host, output_bytes + 2 * sizeof(int)));
    auto* status = reinterpret_cast<int*>(s.host + m + 3);
    cpu::scf::DirectRPAResult out;
    out.omega_ha.resize(m);
    int lwork = 0;
    constexpr auto mode = CUSOLVER_EIG_MODE_NOVECTOR;
    constexpr auto lower = CUBLAS_FILL_MODE_LOWER;
    check(cusolverDnDsyevd_bufferSize(s.solver, mode, lower, m, a, m, w, &lwork), "Dsyevd workspace");
    size_t bytes = 0;
    auto reduce = [&](void* temp, double* source, Partial* dest) {
        ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(temp, bytes, thrust::make_transform_iterator(source, Lift{}), dest, m,
                                                 Combine{}, Partial{}, s.stream));
    };
    reduce(nullptr, diag, sums);
    if (lwork < 1)
        throw std::length_error("Direct RPA invalid solver workspace");
    ATV_CUDA_CHECK(device_malloc(&s.work, std::max(bytes, size_t(lwork) * sizeof(double))));
    ATV_CUDA_CHECK(cudaMemsetAsync(s.status, 0, 2 * sizeof(int), s.stream));
    // First index contiguous. Contract the smaller subspace first in each pair.
    // [x,n,n,n] -> [x,y,n,n] -> [m,x,n] -> [m,m], reusing a for K.
    constexpr auto N = CUBLAS_OP_N;
    const double one = 1;
    const double zero = 0;
    for (int start = 0; start < n; start += tile)
    {
        const int width = std::min(tile, n - start);
        check(cublasDgemm(s.blas, CUBLAS_OP_T, N, x, n2 * width, n, &one, cx, n,
                          ws.ERI + static_cast<size_t>(start) * n3, n, &zero, a, x),
              "mu");
        check(cublasDgemmStridedBatched(s.blas, N, N, x, y, n, &one, a, x, x * n, cy, n, 0, &zero, b, x, m, n * width),
              "nu");
        check(cublasDgemmStridedBatched(s.blas, N, N, m, x, n, &one, b, m, m * n, cx, n, 0, &zero,
                                        c + static_cast<size_t>(start) * m * x, m, m * x, width),
              "lambda");
    }
    check(cublasDgemm(s.blas, N, N, m * x, y, n, &one, c, m * x, cy, n, &zero, a, m * x), "sigma");
    gaps<<<(m + 255) / 256, 256, 0, s.stream>>>(ws.eig, o, v, d, s.status);
    casida<<<dim3((m + 31) / 32, (m + 7) / 8), dim3(32, 8), 0, s.stream>>>(a, d, m, diag, s.status);
    ATV_CUDA_CHECK(cudaGetLastError());
    check(cusolverDnDsyevd(s.solver, mode, lower, m, a, m, w, s.work, lwork, s.status + 1), "Dsyevd");
    roots<<<(m + 255) / 256, 256, 0, s.stream>>>(w, m, s.status);
    ATV_CUDA_CHECK(cudaGetLastError());
    reduce(s.work, diag, sums);
    reduce(s.work, w, sums + 1);
    publish<<<1, 1, 0, s.stream>>>(sums, energy, w + m, s.status);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(s.host, w, output_bytes, cudaMemcpyDeviceToHost, s.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(status, s.status, 2 * sizeof(int), cudaMemcpyDeviceToHost, s.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(s.stream));
    check(status[1], "Dsyevd info");
    if (status[0])
        throw std::runtime_error("Direct RPA nonfinite or unstable response");
    std::copy_n(s.host, m, out.omega_ha.begin());
    out.tr_A = s.host[m];
    out.e_corr = s.host[m + 1];
    out.e_tot = s.host[m + 2];
    return out;
}
} // namespace internal
} // namespace ATV::cuda::scf
