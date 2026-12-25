#pragma once

#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cuda/gpw/internal/kpoint_basis.cuh"

#include <memory>
#include <span>

namespace ATV::cuda::gpw::internal {

/// Frozen Bloch Hamiltonians. The borrowed basis outlives this workspace.
/// H0 and canonical overlap transforms are copied once during setup.
class KpointBands {
  public:
    KpointBands(const KpointBasisDevice& basis,
                std::span<const cpu::gpw::internal::KOrth> orth,
                std::span<const cpu::gpw::internal::CplxMatrix> h0);
    ~KpointBands();

    /// Enqueue one spin on the basis stream. Device potential in Ha,
    /// quadrature weight in bohr³. Output [nk][bands] holds min(rank,bands)
    /// ascending levels in Ha per row, with padding untouched. Check device
    /// info[nk] for nonzero solver status at final retrieval.
    void solve(const double* potential, double weight, int bands,
               double* levels, int* info);

  private:
    struct Workspace;
    std::unique_ptr<Workspace> work_;
};
} // namespace ATV::cuda::gpw::internal
