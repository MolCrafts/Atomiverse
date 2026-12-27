#pragma once

#include "atomiverse/cpu/scf/g0w0.h"
#include "atomiverse/cuda/scf/rhf.cuh"

namespace ATV::cuda::scf {
/// @brief All-electron spectral G0W0 on standalone closed-shell RHF orbitals.
template <>
class G0W0<RHF> {
  public:
    /// @brief Borrow the reference, including any subsequent standalone solve.
    /// @param mf RHF method that outlives this object.
    explicit G0W0(const RHF& mf) : mf_(mf) {}

    /// @brief Solve the nonlinear quasiparticle equation for every orbital.
    /// @return MO spectra [Ha] and frontier energies [eV]. Check converged.
    /// @throws std::runtime_error For missing references or unstable spectra.
    cpu::scf::G0W0Result run() const;

  private:
    const RHF& mf_;
};
} // namespace ATV::cuda::scf
