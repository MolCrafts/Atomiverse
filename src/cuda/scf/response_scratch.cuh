#pragma once
#include "atomiverse/cuda/device/error.cuh"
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

template <class Root>
struct ResponseScratch {
    ResponseScratch() = default;
    void initialize() {
        ATV_CUDA_CHECK(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check_library(cublasCreate(&blas), "cublasCreate");
        check_library(cublasSetStream(blas, stream), "cublasSetStream");
        check_library(cusolverDnCreate(&solver), "cusolverDnCreate");
        check_library(cusolverDnSetStream(solver, stream),
                      "cusolverDnSetStream");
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
