#pragma once
#include "atomiverse/cpu/scf/tdhf.h"
#include "atomiverse/cuda/scf/rhf.cuh"

namespace ATV::cuda::scf {
/// @brief Dense Cartesian CIS on a standalone closed-shell RHF reference.
template <>
class TDA<RHF> {
  public:
    /// @brief Borrow a reference that outlives the response calculation.
    /// @param mf Standalone method, converged before calc_energy().
    explicit TDA(const RHF& mf) : mf_(mf) {}
    /// @brief Solve the lowest Cartesian CIS roots.
    /// @param n_states Root count in [1, occupied × virtual].
    /// @param channel Spin channel.
    /// @return Energies [eV], dipoles [e·Bohr] and dimensionless strengths.
    cpu::scf::ExcitedStatesResult
    solve(int n_states, cpu::scf::ExcitationChannel channel =
                            cpu::scf::ExcitationChannel::singlet) const;

  private:
    const RHF& mf_;
};
} // namespace ATV::cuda::scf
