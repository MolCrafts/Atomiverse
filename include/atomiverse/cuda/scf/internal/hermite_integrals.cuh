/// @file cuda/scf/internal/hermite_integrals.cuh
/// @brief Device shell tiles for ragged RHF bases through g.
#pragma once
#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include <memory>
#include <vector>

namespace ATV::cuda::scf::internal {
class HermiteIntegrals {
  public:
    HermiteIntegrals();
    ~HermiteIntegrals();
    void build(SCFWorkspace& ws, const std::vector<int>& angular,
               const std::vector<int>& atoms, const std::vector<int>& count,
               const std::vector<int>& offset, bool spherical, void* handle,
               double* kinetic, double* attraction, cudaStream_t stream);
    void forces(const SCFWorkspace& ws, cudaStream_t stream) const;

  private:
    struct Storage;
    std::unique_ptr<Storage> data_;
};
} // namespace ATV::cuda::scf::internal
