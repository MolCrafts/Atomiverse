#pragma once
#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#ifndef ATV_GPU_HIP
#include <condition_variable>
#include <cublas_v2.h>
#include <mutex>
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
    thrust::device_vector<int> info;
    thrust::device_vector<double> kernel, rhs, work, temp, scalars;
    int* published{};
    std::mutex mutex;
    std::condition_variable space;
    int outstanding{};
    bool terminal{};
};
#endif
} // namespace ATV::cuda::scf::internal
