#pragma once
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>

namespace ATV::cuda::scf::internal
{
/// Batched occupied-first transformation of Cartesian RHF integrals.
struct TdhfIntegrals
{
    explicit TdhfIntegrals(const SCFWorkspace& ws);
    [[nodiscard]] size_t scratch_size() const;
    void transform(cublasHandle_t blas, double* scratch, double* ovov, double* oovv) const;

  private:
    const SCFWorkspace& ws_;
    int batch_;
};
} // namespace ATV::cuda::scf::internal
