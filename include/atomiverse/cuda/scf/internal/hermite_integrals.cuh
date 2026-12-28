/// @file cuda/scf/internal/hermite_integrals.cuh
/// @brief Device shell tiles for ragged RHF bases through g.
#pragma once
#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include <cstddef>
#include <memory>
#include <vector>

namespace ATV::cuda::scf::internal {
class HermiteIntegrals {
  public:
    HermiteIntegrals();
    ~HermiteIntegrals();
    // CUB segment offsets are local to one axis. The three planes together
    // can exceed INT_MAX even when every segment fits.
    __host__ __device__ static constexpr std::size_t
    derivative_index(int axis, int stride, int slot) {
        return std::size_t(axis) * stride + slot;
    }

    /// Allocate, upload the shells and order the geometry-independent tiles.
    void build(SCFWorkspace& ws, const std::vector<int>& angular,
               const std::vector<int>& atoms, const std::vector<int>& count,
               const std::vector<int>& offset, bool spherical, void* handle,
               cudaStream_t stream);
    /// S, T, V and ERI at `ws.d_atom_pos`; neither allocates nor waits.
    void evaluate(const SCFWorkspace& ws, double* kinetic, double* attraction,
                  cudaStream_t stream) const;
    void forces(const SCFWorkspace& ws, cudaStream_t stream) const;

  private:
    struct Storage;
    std::unique_ptr<Storage> data_;
};
} // namespace ATV::cuda::scf::internal
