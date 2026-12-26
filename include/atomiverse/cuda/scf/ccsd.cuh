/// @file cuda/scf/ccsd.cuh
/// @brief Canonical restricted coupled cluster on a borrowed CUDA reference.
#pragma once

#include "atomiverse/cpu/scf/ccsd.h"
#include "atomiverse/cuda/scf/rhf.cuh"

namespace ATV::cuda::scf {

/// @brief All-electron closed-shell CCSD energy with device amplitude iteration.
class CCSD {
  public:
    /// @brief Bind the canonical reference.
    /// @param mf Borrowed RHF that outlives the solve.
    /// @param diis_in Extrapolate the last eight amplitude vectors.
    /// @param frozen_in Frozen orbitals [count], currently zero only.
    /// @param tol_in Maximum absolute Jacobi increment [dimensionless].
    /// @param max_iter_in Iteration cap [count].
    explicit CCSD(RHF& mf, bool diis_in = true, int frozen_in = 0,
                  double tol_in = 1e-10, int max_iter_in = 100);
    /// @brief Use amplitude DIIS.
    const bool diis;
    /// @brief Frozen orbitals [count].
    const int frozen;
    /// @brief Strict amplitude threshold [dimensionless].
    const double tol;
    /// @brief Iteration cap [count].
    const int max_iter;

    /// @brief Solve and publish the correlated total in Frame units.
    /// @param frame Molecular geometry in run units.
    /// @return Energies [Hartree] and iteration count.
    cpu::scf::CCSDResult run(cpu::Frame& frame);
    /// @brief Solve without changing the geometry or metadata.
    /// @param frame Molecular geometry in run units.
    /// @return Energies [Hartree] and iteration count.
    cpu::scf::CCSDResult run(const cpu::Frame& frame);
    /// @brief Report the last solve status.
    /// @return True on successful convergence.
    bool converged() const { return result_.converged; }

  private:
    friend class RHF;
    struct Storage;
    std::shared_ptr<Storage> storage_;
    void prepare_device_(const SCFWorkspace&, cuda::Context&, cuda::Frame&,
                         bool);
    void evaluate_device_(const SCFWorkspace&, cuda::Context&, cuda::Frame&,
                          bool);
    double retrieve_result_(cuda::Context&);
    RHF& mf_;
    cpu::scf::CCSDResult result_{};
};
} // namespace ATV::cuda::scf
