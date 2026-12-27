#pragma once

#include "atomiverse/cuda/device/compat/cublas_v2.h"
#include "atomiverse/electronic/smearing.h"
#include <memory>
#include <span>
#include <vector>

namespace ATV::cuda::gpw::internal {

/// GPW trial state in device memory. Energies are in Hartree.
struct Filling {
    enum Status { success, invalid_spectrum, no_root } status;
    double mu, alpha, beta, minus_ts;
};

/// Full-spectrum workspace, in k-major order with adjacent spins at each k.
class Metallic {
  public:
    /// Supply normalized quadrature weights and one retained rank per k/spin.
    Metallic(int nao, std::span<const int> ranks,
             std::span<const double> weights, double electrons, double sigma,
             electronic::Smearing kind, int order, double count_tol = 1e-10);

    /// Write device eigenvalues here directly or by stream-ordered D2D copy.
    double* levels(int block) const {
        return levels_.get() + offsets_.at(block);
    }
    const double* occupations(int block) const {
        return occ_.get() + offsets_.at(block);
    }
    const Filling* result() const { return result_.get(); }

    /// Solve for one chemical potential. An inactive device predicate freezes outputs.
    void fill(cudaStream_t stream, const int* active) const;

    /// Form P or W from column-major C on the handle's stream (host scalar mode).
    void project(cublasHandle_t handle, int block,
                 const cuDoubleComplex* columns, bool energy_weighted,
                 cuDoubleComplex* matrix, const int* active) const;

  private:
    template <class T>
    using Device = std::unique_ptr<T, decltype(&cudaFree)>;
    int nao_, blocks_ = 1, degeneracy_, order_;
    double electrons_, sigma_, count_tol_;
    electronic::Smearing kind_;
    std::vector<int> offsets_{0};
    Device<double> levels_{nullptr, cudaFree}, occ_{nullptr, cudaFree},
        weights_{nullptr, cudaFree};
    Device<int> spin_{nullptr, cudaFree};
    Device<Filling> result_{nullptr, cudaFree};
    Device<double3> partial_{nullptr, cudaFree};
    Device<cuDoubleComplex> scaled_{nullptr, cudaFree},
        trial_{nullptr, cudaFree};
};
} // namespace ATV::cuda::gpw::internal
