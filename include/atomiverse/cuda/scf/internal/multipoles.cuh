#pragma once
#ifndef ATV_GPU_HIP
#include <cublas_v2.h>
namespace ATV::cuda::scf {
struct SCFWorkspace;
namespace internal {
struct Multipoles {
    double* device = nullptr;
    double* host = nullptr;
    cublasHandle_t blas = nullptr;
    Multipoles() = default;
    Multipoles(const Multipoles&) = delete;
    Multipoles& operator=(const Multipoles&) = delete;
    ~Multipoles();
    void prepare(const SCFWorkspace&, cudaStream_t);
    void enqueue(const SCFWorkspace&, cudaStream_t);
};
} // namespace internal
} // namespace ATV::cuda::scf
#endif
