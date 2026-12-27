/// @file cuda/scf/ccsd.cuh
/// @brief Canonical coupled cluster on a borrowed CUDA reference.
#pragma once

#include "atomiverse/cpu/scf/cc2.h"
#include "atomiverse/cpu/scf/ccsd.h"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"

namespace ATV::cuda::scf {

/// @brief All-electron closed-shell CCSD energy with device amplitude iteration.
template <>
class CCSD<RHF> {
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
    friend class CC2;
    bool cc2_ = false;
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
CCSD(RHF&, bool = true, int = 0, double = 1e-10, int = 100) -> CCSD<RHF>;

/// @brief All-electron closed-shell CC2 energy on CUDA 12.4 or newer.
class CC2 {
  public:
    /// @brief Bind an unshifted canonical reference.
    /// @param mf Borrowed RHF that outlives this solver.
    /// @param diis_in Enable eight-vector amplitude DIIS.
    /// @param tol_in Maximum absolute amplitude increment (dimensionless).
    /// @param max_iter_in Iteration cap (count).
    explicit CC2(RHF& mf, bool diis_in = true, double tol_in = 1e-10,
                 int max_iter_in = 100)
        : diis(diis_in), tol(tol_in), max_iter(max_iter_in),
          cycle_(mf, diis, 0, tol, max_iter) {
        cycle_.cc2_ = true;
    }
    /// @brief Enable amplitude DIIS.
    const bool diis;
    /// @brief Strict amplitude threshold (dimensionless).
    const double tol;
    /// @brief Iteration cap (count).
    const int max_iter;
    /// @brief Run fresh RHF and CC2 and publish the total in Frame units.
    /// @param frame Molecular geometry in run units.
    /// @return Energies in Hartree and amplitude convergence.
    cpu::scf::CC2Result run(cpu::Frame& frame) {
        const auto r = cycle_.run(frame);
        return {r.e_corr, r.e_tot, r.iterations, r.converged};
    }
    /// @brief Evaluate without publishing.
    /// @param frame Molecular geometry in run units.
    /// @return Energies in Hartree and amplitude convergence.
    cpu::scf::CC2Result run(const cpu::Frame& frame) {
        cpu::Frame scratch(frame);
        return run(scratch);
    }
    /// @brief Report the last solve status.
    /// @return True on successful convergence.
    bool converged() const { return cycle_.converged(); }

  private:
    CCSD<RHF> cycle_;
};

namespace internal {
class DeltaScf;
}
/// @brief All-electron UCCSD ground-state energies on a borrowed CUDA UHF reference.
template <>
class CCSD<UHF> {
  public:
    /// @brief Configure the amplitude iteration.
    /// @param mf UHF reference, must outlive this object.
    /// @param diis Use amplitude DIIS.
    /// @param frozen Frozen occupied orbitals (must be zero).
    /// @param tol Packed increment norm threshold (dimensionless).
    /// @param max_iter Maximum number of Jacobi updates.
    explicit CCSD(UHF& mf, bool diis = true, int frozen = 0, double tol = 1e-10,
                  int max_iter = 100);
    /// @brief Run UHF and UCCSD and publish total energy.
    /// @param frame Geometry and result in Frame units.
    /// @return Energies in Hartree and amplitude convergence.
    cpu::scf::CCSDResult run(cpu::Frame& frame);
    /// @brief Evaluate without publishing.
    /// @param frame Geometry in Frame units.
    /// @return Energies in Hartree and amplitude convergence.
    cpu::scf::CCSDResult run(const cpu::Frame& frame);
    /// @brief Last solve status.
    /// @return Whether both amplitude checks passed.
    bool converged() const { return result_.converged; }
    /// @brief Returned-amplitude diagnostic.
    /// @return Packed increment norm (dimensionless).
    double residual_l2() const { return norm_; }
    /// @brief Returned-amplitude diagnostic.
    /// @return Largest absolute increment (dimensionless).
    double residual_max() const { return maximum_; }
    /// @brief Amplitude mixing enabled.
    const bool diis;
    /// @brief Frozen orbital count.
    const int frozen;
    /// @brief Packed increment tolerance.
    const double tol;
    /// @brief Update budget.
    const int max_iter;

  private:
    friend class UHF;
    void solve(cuda::Context&, cuda::Frame&, const SCFWorkspace&,
               const internal::DeltaScf&);
    UHF& mf_;
    cpu::scf::CCSDResult result_{};
    double norm_ = 0, maximum_ = 0;
};
CCSD(UHF&, bool = true, int = 0, double = 1e-10, int = 100) -> CCSD<UHF>;
} // namespace ATV::cuda::scf
