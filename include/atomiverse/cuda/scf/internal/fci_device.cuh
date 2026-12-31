/// @file cuda/scf/internal/fci_device.cuh
/// @brief Full CI workspace for one RHF handoff.
#pragma once

#include "atomiverse/cpu/scf/fci.h"
#include "atomiverse/cuda/scf/internal/eigen_solver.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>
#include <cstdint>

namespace ATV::cuda
{
struct Context;
}

namespace ATV::cuda::scf::internal
{
struct FciPacket;

class FCIDevice
{
  public:
    explicit FCIDevice(SolverContext ctx) : ctx_(ctx) {}
    ~FCIDevice();
    FCIDevice(const FCIDevice&) = delete;
    FCIDevice& operator=(const FCIDevice&) = delete;

    void prepare_device_(const SCFWorkspace& /*ws*/, cuda::Context& /*unused*/, cuda::Frame& /*frame*/,
                         bool /*unused*/);
    void evaluate_device_(const SCFWorkspace& /*ws*/, cuda::Context& /*unused*/, cuda::Frame& /*frame*/,
                          bool /*unused*/);
    double retrieve_result_(cuda::Context& /*unused*/);
    [[nodiscard]] const cpu::scf::FCIResult& result() const { return result_; }

  private:
    cpu::scf::FCIResult result_{};
    SolverContext ctx_;
    SCFWorkspace ci_;
    EigenSolver solver_;
    cublasHandle_t blas_ = nullptr;
    int strings_ = 0, occupied_ = 0, orbitals_ = 0;
    std::uint64_t* masks_ = nullptr;
    double *first_ = nullptr, *second_ = nullptr, *h_ = nullptr;
    double *work_ = nullptr, *residual_ = nullptr;
    cusolverDnHandle_t dense_ = nullptr;
    int work_size_ = 0;
    FciPacket *packet_ = nullptr, *host_ = nullptr;
};
} // namespace ATV::cuda::scf::internal
