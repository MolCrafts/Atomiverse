#pragma once

#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>

#include <vector>

namespace ATV::cuda::scf::internal {
class PolarResponse {
  public:
    PolarResponse() = default;
    ~PolarResponse();
    PolarResponse(const PolarResponse&) = delete;
    PolarResponse& operator=(const PolarResponse&) = delete;

    void build(int n, int no, int ncart, cudaStream_t stream);
    double retrieve(const SCFWorkspace& ws, cuda::Frame& frame,
                    cudaStream_t stream);
    std::vector<double> positions_bohr;
    double* dipoles = nullptr;
    double* tensor() const;

  private:
    struct Packet;
    Packet *packet_ = nullptr, *host_ = nullptr;
    double *h_ = nullptr, *lu_ = nullptr, *first_ = nullptr, *second_ = nullptr;
    double *rhs_ = nullptr, *u_ = nullptr, *residual_ = nullptr,
           *work_ = nullptr;
    int* pivots_ = nullptr;
    void* scratch_ = nullptr;
    std::size_t bytes_ = 0;
    cublasHandle_t blas_ = nullptr;
    cusolverDnHandle_t solver_ = nullptr;
};

void launch_dipoles(double* out, const SCFWorkspace& ws, int ncart,
                    const int* counts, const int* offsets, cudaStream_t stream);
} // namespace ATV::cuda::scf::internal
