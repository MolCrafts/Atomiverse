#pragma once
#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#ifndef ATV_GPU_HIP
#include <condition_variable>
#include <cublas_v2.h>
#include <mutex>
#include <thrust/device_vector.h>
#endif
namespace ATV::cuda::scf::internal
{
void ts_skeleton(const SCFWorkspace& /*w*/, const double* D, const double* W, double* grad, cudaStream_t /*s*/);
#ifndef ATV_GPU_HIP
class TsResponse
{
  public:
    TsResponse() = default;
    TsResponse(const TsResponse&) = delete;
    TsResponse& operator=(const TsResponse&) = delete;
    ~TsResponse();
    void prepare(const SCFWorkspace& /*w*/, cudaStream_t /*s*/);
    void solve(const SCFWorkspace& /*w*/, const double* potential);
    void check() const;
    [[nodiscard]] cublasHandle_t blas() const { return blas_; }
    /// @brief Relaxed density of the solved response.
    [[nodiscard]] thrust::device_vector<double>& density() { return density_; }
    /// @brief Energy-weighted density that contracts with the overlap derivatives.
    [[nodiscard]] thrust::device_vector<double>& overlap() { return overlap_; }

  private:
    cublasHandle_t blas_{};
    thrust::device_vector<double> density_, overlap_;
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
