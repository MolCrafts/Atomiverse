#pragma once

#include "atomiverse/cpu/scf/adc.h"

namespace ATV::cpu {
class Frame;
}

namespace ATV::cuda::scf {
class RHF;

/// @brief Closed-shell IP-ADC(2) using the live orbitals of a CUDA RHF.
/// Each operation runs RHF on the supplied read-only geometry. Full spectra
/// are supported through order 215, larger spaces support up to 16 roots.
class ADC {
  public:
    /// @brief Borrow the reference for subsequent ionizations.
    /// @param hf CUDA RHF that outlives this operation.
    explicit ADC(RHF& hf) : hf_(hf) {}

    /// @brief Compute ordinary ionizations.
    /// @param frame Geometry [Å] with atomic numbers.
    /// @param n_states Number of roots, at most the occupied count.
    /// @return Sorted ionizations [eV] and all-electron MP2 correlation [Ha].
    cpu::scf::IPADC2Result ip_adc2(const cpu::Frame& frame,
                                   int n_states = 1) const;

    /// @brief Restrict holes to excitations involving a core orbital.
    /// @param frame Geometry [Å] with atomic numbers.
    /// @param n_core Number of lowest occupied orbitals selected.
    /// @param n_states Number of roots in the restricted space.
    /// @return Sorted ionizations [eV] and all-electron MP2 correlation [Ha].
    cpu::scf::IPADC2Result cvs_ip_adc2(const cpu::Frame& frame, int n_core,
                                       int n_states = 1) const;

  private:
    RHF& hf_;
};
} // namespace ATV::cuda::scf
