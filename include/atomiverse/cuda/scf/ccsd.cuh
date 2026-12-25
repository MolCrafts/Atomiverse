#pragma once
#include "atomiverse/cpu/scf/ccsd.h"
#include "atomiverse/cuda/scf/uhf.cuh"

namespace ATV::cuda::scf {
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
