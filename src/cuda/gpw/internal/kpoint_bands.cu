#include "atomiverse/cuda/device/compat/cublas_v2.h"
#include "atomiverse/cuda/device/compat/cusolverDn.h"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/gpw/internal/kpoint_bands.cuh"
#include "atomiverse/cuda/gpw/internal/kpoint_integrate.cuh"

#include <algorithm>
#include <stdexcept>

namespace ATV::cuda::gpw::internal {
namespace {
using Complex = cuDoubleComplex;

void require_success(int status, const char* operation) {
    if (status)
        throw std::runtime_error(std::string(operation) + " failed with status "
                                 + std::to_string(status));
}

struct Batch {
    int first, count, rank;
    size_t device_bytes = 0, host_bytes = 0;
};

#if !defined(ATV_GPU_HIP) && CUDART_VERSION >= 12060
#define ATV_GPW_BATCHED_HEEV
#endif
} // namespace

struct KpointBands::Workspace {
    KpointIntegrateDevice integral;
    cudaStream_t stream;
    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t solver = nullptr;
#ifdef ATV_GPW_BATCHED_HEEV
    cusolverDnParams_t params = nullptr;
    std::vector<char> host;
#endif
    std::vector<Batch> batches;
    thrust::device_vector<Complex> x, hx, projected, scratch;
    thrust::device_vector<double> eigen;

    ~Workspace() {
#ifdef ATV_GPW_BATCHED_HEEV
        if (params)
            cusolverDnDestroyParams(params);
#endif
        if (solver)
            cusolverDnDestroy(solver);
        if (blas)
            cublasDestroy(blas);
    }
};

KpointBands::~KpointBands() = default;

KpointBands::KpointBands(const KpointBasisDevice& basis,
                         std::span<const cpu::gpw::internal::KOrth> orth,
                         std::span<const cpu::gpw::internal::CplxMatrix> h0)
    : work_(std::make_unique<Workspace>()) {
    auto& w = *work_;
    const int n = basis.nb();
    const size_t nn = size_t(n) * n;
    if (orth.size() != size_t(basis.nk()) || h0.size() != orth.size())
        throw std::invalid_argument("GPW bands: inconsistent path length");
    std::vector<Complex> x(nn * orth.size());
    for (int k = 0; k < basis.nk(); ++k) {
        const auto& transform = orth[k].X;
        const int m = transform.shape()[1];
        if (transform.shape()[0] != n || m < 1 || m > n || h0[k].shape()[0] != n
            || h0[k].shape()[1] != n)
            throw std::invalid_argument(
                "GPW bands: inconsistent AO dimensions");
        if (w.batches.empty() || w.batches.back().rank != m)
            w.batches.push_back({k, 0, m});
        ++w.batches.back().count;
        for (int j = 0; j < m; ++j)
            for (int i = 0; i < n; ++i) {
                const auto z = transform(i, j);
                x[k * nn + j * n + i] =
                    make_cuDoubleComplex(z.real(), z.imag());
            }
    }
    w.stream = basis.stream();
    w.integral.build(basis);
    w.x.assign(x.begin(), x.end());
    w.hx.resize(nn);
    const int batch =
        std::max_element(w.batches.begin(), w.batches.end(),
                         [](auto a, auto b) { return a.count < b.count; })
            ->count;
    w.projected.resize(nn * batch);
    w.eigen.resize(size_t(n) * batch);
    require_success(cublasCreate(&w.blas), "cublasCreate");
    require_success(cublasSetStream(w.blas, w.stream), "cublasSetStream");
    require_success(cusolverDnCreate(&w.solver), "cusolverDnCreate");
    require_success(cusolverDnSetStream(w.solver, w.stream),
                    "cusolverDnSetStream");
#ifdef ATV_GPW_BATCHED_HEEV
    require_success(cusolverDnCreateParams(&w.params),
                    "cusolverDnCreateParams");
#endif
    size_t bytes = 0;
    for (auto& b : w.batches) {
        auto* a = w.projected.data().get();
        auto* e = w.eigen.data().get();
#ifdef ATV_GPW_BATCHED_HEEV
        require_success(cusolverDnXsyevBatched_bufferSize(
                            w.solver, w.params, CUSOLVER_EIG_MODE_NOVECTOR,
                            CUBLAS_FILL_MODE_LOWER, b.rank, CUDA_C_64F, a,
                            b.rank, CUDA_R_64F, e, CUDA_C_64F, &b.device_bytes,
                            &b.host_bytes, b.count),
                        "XsyevBatched_bufferSize");
        w.host.resize(std::max(w.host.size(), b.host_bytes));
#else
        int lwork = 0;
        require_success(
            cusolverDnZheevd_bufferSize(w.solver, CUSOLVER_EIG_MODE_NOVECTOR,
                                        CUBLAS_FILL_MODE_LOWER, b.rank, a,
                                        b.rank, e, &lwork),
            "Zheevd_bufferSize");
        b.device_bytes = size_t(lwork) * sizeof(Complex);
#endif
        bytes = std::max(bytes, b.device_bytes);
    }
    w.scratch.resize((bytes + sizeof(Complex) - 1) / sizeof(Complex));
    for (int k = 0; k < basis.nk(); ++k)
        w.integral.upload_H0(k, h0[k].data());
    ATV_CUDA_CHECK(cudaStreamSynchronize(w.stream));
}

void KpointBands::solve(const double* potential, double weight, int bands,
                        double* levels, int* info) {
    auto& w = *work_;
    const int n = w.integral.nb();
    if (bands < 1 || !levels || !info || !potential)
        throw std::invalid_argument(
            "GPW bands: missing buffers or invalid band count");
    const auto one = make_cuDoubleComplex(1, 0),
               zero = make_cuDoubleComplex(0, 0);
    auto* hx = w.hx.data().get();
    auto* a = w.projected.data().get();
    auto* e = w.eigen.data().get();
    for (const auto& b : w.batches) {
        const int m = b.rank;
        for (int j = 0; j < b.count; ++j) {
            const int k = b.first + j;
            w.integral.integrate(potential, weight, k);
            w.integral.assemble_H(k);
            // Only H is row-major. Transpose without conjugating to read it
            // in column-major BLAS, then project with the adjoint of X.
            const auto* h = static_cast<const Complex*>(w.integral.d_H());
            const auto* x = w.x.data().get() + size_t(k) * n * n;
            require_success(cublasZgemm(w.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m,
                                        n, &one, h, n, x, n, &zero, hx, n),
                            "H X");
            require_success(cublasZgemm(w.blas, CUBLAS_OP_C, CUBLAS_OP_N, m, m,
                                        n, &one, x, n, hx, n, &zero,
                                        a + size_t(j) * m * m, m),
                            "X* H X");
        }
#ifdef ATV_GPW_BATCHED_HEEV
        require_success(cusolverDnXsyevBatched(
                            w.solver, w.params, CUSOLVER_EIG_MODE_NOVECTOR,
                            CUBLAS_FILL_MODE_LOWER, m, CUDA_C_64F, a, m,
                            CUDA_R_64F, e, CUDA_C_64F, w.scratch.data().get(),
                            b.device_bytes, w.host.data(), b.host_bytes,
                            info + b.first, b.count),
                        "XsyevBatched");
#else
        for (int j = 0; j < b.count; ++j)
            require_success(
                cusolverDnZheevd(
                    w.solver, CUSOLVER_EIG_MODE_NOVECTOR,
                    CUBLAS_FILL_MODE_LOWER, m, a + size_t(j) * m * m, m,
                    e + size_t(j) * m, w.scratch.data().get(),
                    b.device_bytes / sizeof(Complex), info + b.first + j),
                "Zheevd");
#endif
        for (int j = 0; j < b.count; ++j)
            ATV_CUDA_CHECK(cudaMemcpyAsync(levels + size_t(b.first + j) * bands,
                                           e + size_t(j) * m,
                                           std::min(m, bands) * sizeof(double),
                                           cudaMemcpyDeviceToDevice, w.stream));
    }
}
} // namespace ATV::cuda::gpw::internal
