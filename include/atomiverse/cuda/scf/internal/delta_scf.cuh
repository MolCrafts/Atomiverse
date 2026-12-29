/// @file cuda/scf/internal/delta_scf.cuh
/// @brief Device state for a pair of UHF solves with one alpha promotion.
#pragma once

#include "atomiverse/cpu/scf/scf_enums.h"
#include "atomiverse/cuda/scf/internal/hf_control.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>
#include <memory>

namespace ATV::cpu::scf
{
class SlaterDeterminant;
}

namespace ATV::cuda::scf::internal
{

/// Occupation selection (MOM/IMOM) of the excited solve.
class DeltaScf
{
  public:
    DeltaScf(int n, int na, int nb, cpu::scf::MomStyle style, cudaStream_t stream);
    /// @param ws,beta Accepted ground-state orbitals; receives the densities.
    void promote(cublasHandle_t handle, SCFWorkspace& ws, UhfBeta& beta, int from, int to);
    const double* select(int spin, cublasHandle_t handle, const double* C, double* prime, const double* S);
    /// Keep the occupations when iteration `step` has just been accepted.
    void keep_occupations(const HfStatus* status, int step);
    /// Read back the accepted excited determinant.
    std::unique_ptr<cpu::scf::SlaterDeterminant> retrieve(const SCFWorkspace& ws, const UhfBeta& beta);

    [[nodiscard]] bool excited() const { return excited_; }

  private:
    struct Spin
    {
        int k;
        thrust::device_vector<double> weighted, occupied, mask, occupations;
        Spin(int n, int count);
    };
    int n_;
    bool excited_ = false;
    cpu::scf::MomStyle style_;
    cudaStream_t stream_;
    // NOLINTNEXTLINE(cppcoreguidelines-use-default-member-init,modernize-use-default-member-init): the constructor knows the sizes
    Spin spins_[2];
    thrust::device_vector<double> projection_, scores_, sorted_;
    thrust::device_vector<int> indices_, order_;
    thrust::device_vector<char> scratch_;
};
} // namespace ATV::cuda::scf::internal
