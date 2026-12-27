/// @file cuda/scf/internal/delta_scf.cuh
/// @brief Device state for a pair of UHF solves with one alpha promotion.
#pragma once

#include "atomiverse/cpu/scf/delta_scf.h"
#include "atomiverse/cpu/scf/scf_enums.h"
#include "atomiverse/cuda/scf/internal/solver_context.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>

namespace ATV::cpu::scf {
class SlaterDeterminant;
}

namespace ATV::cuda::scf {
class UHF;
template <class Method>
class CCSD;
} // namespace ATV::cuda::scf
namespace ATV::cuda::scf::internal {

struct DeltaStatus {
    int polishing, iterations, failed;
    double energy;
};

class DeltaScf {
  public:
    DeltaScf(int n, int na, int nb, cpu::scf::MomStyle style,
             cudaStream_t stream);
    void promote(cublasHandle_t handle, SCFWorkspace& ws, UhfBeta& beta,
                 int from, int to);
    const double* select(int spin, cublasHandle_t handle, const double* C,
                         double* prime, const double* S);
    void mix(DIISMixer& alpha, DIISMixer& beta, const SolverContext& ctx,
             SCFWorkspace& ws, SCFWorkspace& other);
    void diagonalize(EigenSolver& solver, const SolverContext& ctx,
                     SCFWorkspace& ws);
    void check(const SolverContext& ctx, SCFWorkspace& ws, UhfBeta& beta);
    cpu::scf::DeltaScfResult
    retrieve(const SCFWorkspace& ws,
             std::unique_ptr<cpu::scf::SlaterDeterminant>& determinant);

    bool excited() const { return state_ == 1; }

  private:
    friend class ATV::cuda::scf::CCSD<ATV::cuda::scf::UHF>;
    struct Spin {
        int k;
        thrust::device_vector<double> weighted, occupied, mask, coefficients,
            energies, occupations;
        Spin(int n, int count);
    };
    int n_, state_ = 0;
    cpu::scf::MomStyle style_;
    cudaStream_t stream_;
    Spin spins_[2];
    thrust::device_vector<DeltaStatus> status_;
    thrust::device_vector<double> projection_, scores_, sorted_;
    thrust::device_vector<int> indices_, order_;
    thrust::device_vector<char> scratch_;
};
} // namespace ATV::cuda::scf::internal
