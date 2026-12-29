#pragma once
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/internal/npa_basis.h"
#include "atomiverse/cuda/scf/internal/eigen_solver.cuh"
#include <array>
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>
#include <vector>

namespace ATV::cuda::scf::internal
{
struct UhfBeta;

class NpaDevice
{
  public:
    explicit NpaDevice(SolverContext ctx) : ctx_(ctx) {}
    ~NpaDevice();
    NpaDevice(const NpaDevice&) = delete;
    NpaDevice& operator=(const NpaDevice&) = delete;
    void build(cpu::scf::BasisSet basis, const std::vector<int>& species, int n);
    void build(const cpu::scf::internal::NpaBasis& basis);
    void evaluate(const SCFWorkspace& ws, const UhfBeta* beta);
    // Read only after the owning stream's final energy retrieval.
    [[nodiscard]] std::vector<std::array<double, 2>> result() const;

  private:
    struct Batch
    {
        int first, count, order;
    };
    SolverContext ctx_;
    int n_ = 0, atoms_ = 0, spins_ = 0, work_size_ = 0;
    std::vector<Batch> batches_;
    struct NpaBlock* blocks_ = nullptr;
    int* indices_ = nullptr;
    double* weights_ = nullptr;
    double* scratch_ = nullptr;
    std::size_t reduce_bytes_ = 0;
    double* work_ = nullptr;
    int* info_ = nullptr;
    double* output_ = nullptr;
    double* host_ = nullptr;
    cublasHandle_t blas_ = nullptr;
    cusolverDnHandle_t solver_ = nullptr;
    syevjInfo_t params_ = nullptr;
    std::array<int, 3> gram_blocks_{};
    std::array<EigenSolver, 3> gram_;
    std::array<SCFWorkspace, 3> spaces_{};
};
} // namespace ATV::cuda::scf::internal
