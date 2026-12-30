#pragma once
#include "atomiverse/cpu/scf/tkatchenko_scheffler.h"
#include "atomiverse/cuda/scf/rhf.cuh"

namespace ATV::cuda::scf
{
/// @brief Isolated post-RHF TS with relaxed Hirshfeld forces (H, C, O).
class TkatchenkoScheffler
{
  public:
    /// @brief Borrow an RHF method for the lifetime of this property.
    /// @param hf Vacuum STO-3G RHF method.
    /// @param sr Dimensionless radius scale.
    /// @param damping Dimensionless Fermi steepness.
    TkatchenkoScheffler(RHF& hf, double sr, double damping);
    /// @brief Publish corrected energy and forces, reusing a matching RHF force result.
    /// @param frame Isolated molecule in run units (default Å).
    /// @return RHF + TS energy [eV] and forces [eV/Å].
    cpu::scf::GradientResult calc_forces(cpu::Frame& frame);
    /// @brief Results for one atom in Frame order, in atomic units.
    using Atom = cpu::scf::TkatchenkoScheffler::Atom;
    /// @brief The dispersion part of one calculation.
    using Correction = cpu::scf::TkatchenkoScheffler::Correction;
    /// @brief The dispersion part of the last `calc_forces`.
    [[nodiscard]] const Correction& correction() const { return correction_; }

  private:
    RHF& hf_;
    double sr_, damping_;
    Correction correction_;
};
} // namespace ATV::cuda::scf
