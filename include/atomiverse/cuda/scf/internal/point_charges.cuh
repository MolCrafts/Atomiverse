#pragma once

#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cuda/scf/scf_workspace.cuh"

namespace ATV::cuda::scf::internal {

/// Standalone s/p embedding, owned for one RHF calculation.
class PointCharges {
  public:
    PointCharges() = default;
    void prepare(const SCFWorkspace& ws,
                 const std::vector<cpu::EmbeddingSite>& sites, bool self,
                 void* stream);
    PointCharges(const PointCharges&) = delete;
    PointCharges& operator=(const PointCharges&) = delete;
    ~PointCharges();
    void add_forces(const SCFWorkspace& ws, void* stream);
    void retrieve(std::vector<cpu::EmbeddingForce>& forces, void* stream) const;

  private:
    int count_ = 0;
    cpu::EmbeddingSite* sites_ = nullptr;
    cpu::EmbeddingForce* forces_ = nullptr;
    bool self_ = false;
    int* singular_ = nullptr;
};
} // namespace ATV::cuda::scf::internal
