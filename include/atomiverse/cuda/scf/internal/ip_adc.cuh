#pragma once

#include "atomiverse/core/scf/internal/ip_adc_space.h"
#include "atomiverse/cuda/scf/adc.cuh"
#include "atomiverse/cuda/scf/internal/eigen_solver.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <vector>

namespace ATV::cuda::scf::internal
{

struct IpRequest
{
    int core = 0, roots = 0;
    cpu::scf::IPADC2Result result;
};

class IpAdcDevice
{
  public:
    IpAdcDevice(const SCFWorkspace& ws, IpRequest& request, SolverContext ctx);
    ~IpAdcDevice();
    IpAdcDevice(const IpAdcDevice&) = delete;
    IpAdcDevice& operator=(const IpAdcDevice&) = delete;
    void evaluate(const SCFWorkspace& ws);

  private:
    void release() noexcept;
    double* allocate(std::size_t count);
    IpRequest& request_;
    SolverContext ctx_;
    ATV::scf::internal::IpAdcSpace space_;
    SCFWorkspace projected_;
    EigenSolver solver_;
    cublasHandle_t blas_ = nullptr;
    std::vector<double*> buffers_;
    double *first_, *second_, *ovvo_, *ovoo_, *weighted_, *terms_, *matrix_, *coupling_, *diag_;
    double *basis_, *action_, *ritz_, *residual_, *packet_, *host_ = nullptr;
    int* status_;
    void* scratch_;
    std::size_t bytes_ = 0;
};
} // namespace ATV::cuda::scf::internal
