#pragma once

#include "atomiverse/cuda/device/compat/cublas_v2.h"
#include "atomiverse/cuda/device/compat/cusolverDn.h"
#include "atomiverse/cuda/observe/lowdin.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"

namespace ATV::cuda::scf::internal
{

/// One standalone solve. Borrows the live Cartesian basis and occupied orbitals.
class Lowdin
{
  public:
    Lowdin() = default;
    Lowdin(const Lowdin&) = delete;
    Lowdin& operator=(const Lowdin&) = delete;
    ~Lowdin();
    void build(cudaStream_t stream, const SCFWorkspace& ws, const UhfBeta* beta);
    void enqueue();
    // Called only after the standalone energy retrieval has completed.
    [[nodiscard]] std::shared_ptr<const LowdinOutputs> result() const;
    [[nodiscard]] const double* ao_populations() const { return ao_; }

  private:
    const SCFWorkspace* ws_ = nullptr;
    const UhfBeta* beta_ = nullptr;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t blas_ = nullptr;
    cusolverDnHandle_t solver_ = nullptr;
    int lwork_ = 0;
    double *metric_ = nullptr, *roots_ = nullptr, *eig_ = nullptr, *occupied_ = nullptr, *projected_ = nullptr,
           *ao_ = nullptr, *atoms_ = nullptr, *work_ = nullptr, *host_ = nullptr;
    int *status_ = nullptr, *host_status_ = nullptr;
};
} // namespace ATV::cuda::scf::internal
