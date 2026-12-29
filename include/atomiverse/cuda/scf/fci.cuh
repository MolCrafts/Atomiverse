/// @file cuda/scf/fci.cuh
/// @brief Full configuration interaction on a CUDA RHF reference.
#pragma once

#include "atomiverse/cpu/scf/fci.h"

namespace ATV::cpu
{
class Frame;
}

namespace ATV::cuda::scf
{
class RHF;

/// @brief Full CI for a supported reference method.
template <class Method>
class FCI;

/// @brief Dense closed-shell full CI over all orbitals of a borrowed RHF.
template <>
class FCI<RHF>
{
  public:
    /// @brief Bind the reference used to generate the canonical orbitals.
    /// @param mf CUDA RHF that outlives the calculation.
    explicit FCI(RHF& mf) : mf_(mf) {}

    /// @brief Solve RHF and full CI with up to 14 orbitals and 2000 determinants.
    /// @param frame Molecular geometry in the Frame's run units.
    /// @return Total and correlation energies [Hartree].
    cpu::scf::FCIResult calc_energy(cpu::Frame& frame);

  private:
    RHF& mf_;
};
} // namespace ATV::cuda::scf
