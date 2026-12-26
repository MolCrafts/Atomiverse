#pragma once
#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#ifndef ATV_GPU_HIP
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <thrust/device_vector.h>
#endif
namespace ATV::cuda::scf::internal {
void ts_skeleton(const SCFWorkspace&, const double* density,
                 const double* overlap, double* gradient, cudaStream_t);
#ifndef ATV_GPU_HIP
class TsResponse {
  public:
    TsResponse() = default;
    TsResponse(const TsResponse&) = delete;
    TsResponse& operator=(const TsResponse&) = delete;
    ~TsResponse();
    void prepare(const SCFWorkspace&, cudaStream_t);
    void solve(const SCFWorkspace&, const double* potential);
    void check() const;
    cublasHandle_t blas{};
    thrust::device_vector<double> density, overlap;

  private:
    cudaStream_t stream{};
    cusolverDnHandle_t solver{};
    thrust::device_vector<int> info, pivots;
    thrust::device_vector<double> kernel, first, second, hessian, rhs, work,
        temp;
};
#endif
} // namespace ATV::cuda::scf::internal
