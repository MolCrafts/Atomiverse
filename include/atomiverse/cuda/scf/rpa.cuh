#pragma once

#include "atomiverse/cpu/scf/rpa.h"
#include "atomiverse/cuda/scf/rhf.cuh"

namespace ATV::cuda::scf
{
/// @brief All-electron direct RPA on standalone closed-shell RHF orbitals.
template <>
class DirectRPA<RHF>
{
  public:
    /// @brief Borrow the reference, including any subsequent standalone solve.
    /// @param mf RHF method that outlives this object.
    explicit DirectRPA(const RHF& mf) : mf_(mf) {}

    /// @brief Solve the full Coulomb-only singlet problem.
    /// @return Correlation and total energies, trace and ordered roots [Hartree].
    /// @throws std::runtime_error For missing references or unstable spectra.
    [[nodiscard]] cpu::scf::DirectRPAResult run() const;

  private:
    const RHF& mf_;
};
} // namespace ATV::cuda::scf
