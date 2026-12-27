#pragma once
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/device_integrals.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include <cmath>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <stdexcept>
#include <string>
namespace ATV::cuda::scf::internal {
inline void check_library(int status, const char* operation) {
    if (status)
        throw std::runtime_error(std::string(operation) + " failed with status "
                                 + std::to_string(status));
}

// Three Cartesian components of sqrt(2) P^T (C_occ^T r C_virt).
// Scratch consists of three copies each of AO, occupied projection,
// occupied-virtual projection and root moments.
inline double* singlet_dipoles(const SCFWorkspace& ws, const int* offsets,
                               cublasHandle_t blas, cudaStream_t stream,
                               const double* P, int k, double* ao) {
    const int n = ws.n, o = ws.n_occ, v = n - o, n2 = n * n, m = o * v;
    const double *co = ws.C, *cv = co + n * o;
    constexpr auto N = CUBLAS_OP_N, T = CUBLAS_OP_T;
    const double one = 1, zero = 0;
    double *proj = ao + 3 * n2, *R = proj + 3 * n * o, *mu = R + 3 * m;
    launch_position_integrals(ao, ws, offsets, stream);
    ATV_CUDA_CHECK(cudaGetLastError());
    check_library(cublasDgemmStridedBatched(blas, T, N, o, n, n, &one, co, n, 0,
                                            ao, n, n2, &zero, proj, o, o * n,
                                            3),
                  "occupied projection");
    check_library(cublasDgemmStridedBatched(blas, N, N, o, v, n, &one, proj, o,
                                            o * n, cv, n, 0, &zero, R, o, m, 3),
                  "virtual projection");
    const double scale = std::sqrt(2.);
    check_library(
        cublasDgemm(blas, T, N, k, 3, m, &scale, P, m, R, m, &zero, mu, k),
        "dipoles");
    return mu;
}

template <class Root>
struct ResponseScratch {
    ResponseScratch() = default;
    void initialize(size_t count, size_t ints, int k) {
        ATV_CUDA_CHECK(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check_library(cublasCreate(&blas), "cublasCreate");
        check_library(cublasSetStream(blas, stream), "cublasSetStream");
        check_library(cusolverDnCreate(&solver), "cusolverDnCreate");
        check_library(cusolverDnSetStream(solver, stream),
                      "cusolverDnSetStream");
        size_t free, total;
        ATV_CUDA_CHECK(cudaMemGetInfo(&free, &total));
        if (count * sizeof(double) + ints * sizeof(int) + k * sizeof(Root)
            > free)
            throw std::length_error(
                "CUDA response: insufficient device memory");
        ATV_CUDA_CHECK(device_malloc(&data, count * sizeof(double)));
        ATV_CUDA_CHECK(device_malloc(&status, ints * sizeof(int)));
        ATV_CUDA_CHECK(device_malloc(&device, k * sizeof(Root)));
        ATV_CUDA_CHECK(cudaMallocHost(&host, k * sizeof(Root)));
    }

    void retrieve(int k) const {
        ATV_CUDA_CHECK(cudaGetLastError());
        ATV_CUDA_CHECK(cudaMemcpyAsync(host, device, k * sizeof(Root),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    ResponseScratch(const ResponseScratch&) = delete;
    ResponseScratch& operator=(const ResponseScratch&) = delete;

    cudaStream_t stream{};
    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    double *data{}, *work{};
    int* status{};
    Root *device{}, *host{};
    ~ResponseScratch() {
        if (solver)
            cusolverDnDestroy(solver);
        if (blas)
            cublasDestroy(blas);
        cudaFree(data);
        cudaFree(work);
        cudaFree(status);
        cudaFree(device);
        if (host)
            cudaFreeHost(host);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

} // namespace ATV::cuda::scf::internal
