#pragma once
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/device/compat/cublas_v2.h"
#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include "atomiverse/cuda/device/compat/cusolverDn.h"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include <array>
#include <optional>
#include <vector>

namespace ATV::cuda::scf {
class RHF;
namespace internal {
using Points = std::vector<std::array<double, 3>>;

// One request lives across RHF setup, iteration and final retrieval.
struct EspPrimitive;
struct EspGrid;
class EspFit {
  public:
    EspFit(const cpu::Frame& frame, Points grid,
           std::optional<units::Unit> grid_unit);
    EspFit(const cpu::Frame& frame, EspGrid& grid);
    ~EspFit();
    EspFit(const EspFit&) = delete;
    EspFit& operator=(const EspFit&) = delete;
    std::vector<double> molecular(RHF& method);
    std::vector<double> supplied(std::vector<double> values, double total,
                                 std::optional<units::Unit> potential_unit);
    void prepare(cudaStream_t stream, const SCFWorkspace* ws);
    // Device samples owned by this prepared fit, valid until solve or destruction.
    const double* electronic_potential(const SCFWorkspace& ws, double* density);
    double solve(const SCFWorkspace* ws, const double* energy);

  private:
    const cpu::Frame& frame_;
    Points grid_;
    units::PhysicalUnits source_;
    units::Conversion charge_;
    double total_ = 0;
    int atoms_, points_;
    std::vector<double> charges_;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t blas_ = nullptr;
    cusolverDnHandle_t solver_ = nullptr;
    double *grid_d_ = nullptr, *sites_ = nullptr, *design_ = nullptr,
           *potential_ = nullptr, *matrix_ = nullptr, *rhs_ = nullptr,
           *eigen_ = nullptr, *projection_ = nullptr, *work_ = nullptr,
           *cart_ = nullptr, *temp_ = nullptr, *host_ = nullptr;
    int* info_ = nullptr;
    int lwork_ = 0;
    void prepare_pairs(const SCFWorkspace& ws);
    EspPrimitive* pairs_ = nullptr;
    double* descriptors_ = nullptr;
    int counts_[9] = {};
    void* charge_scratch_ = nullptr;
    size_t charge_bytes_ = 0;
    void* reduction_ = nullptr;
    size_t bytes_ = 0;
    double* partial_ = nullptr;
    int *offsets_ = nullptr, stride_ = 0, batch_ = 0;
};
} // namespace internal
} // namespace ATV::cuda::scf
