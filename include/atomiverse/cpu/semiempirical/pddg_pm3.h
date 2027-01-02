/// @file cpu/semiempirical/pddg_pm3.h
/// @brief Pairwise distance directed Gaussian correction to reparameterized PM3.
#pragma once

#include "atomiverse/cpu/semiempirical/nddo_method.h"

namespace ATV::cpu::semiempirical
{
/// @brief Molecular PDDG/PM3 for neutral closed-shell H, C, N and O.
/// Repasky, Chandrasekhar and Jorgensen, J. Comput. Chem. 23, 1601 (2002).
/// The fitted atomic energies enter only the heat of formation.
class PDDGPM3 final : public NddoMethod
{
  public:
    /// @param charge Total molecular charge [e], must be zero.
    /// @param multiplicity Spin multiplicity 2S+1, must be one.
    explicit PDDGPM3(int charge = 0, int multiplicity = 1);

    /// @brief Prepare orbitals and discard any previous density.
    /// @param frame Molecular geometry in Frame units.
    void build(const cpu::Frame& frame);
    /// @brief Write total energy and Mulliken charges while preserving forces.
    /// @param frame Geometry and output in Frame units.
    /// @return Borrowed result with energy [eV], heat [kcal/mol] and charges [e].
    ATV::semiempirical::NDDOResult& calc_energy(cpu::Frame& frame);
    /// @brief Also overwrite the Cartesian forces with the negative energy gradient.
    /// @param frame Geometry and output in Frame units.
    /// @return Borrowed result including forces [eV/Å].
    ATV::semiempirical::NDDOResult& calc_forces(cpu::Frame& frame);
    /// @return Latest result, valid until the next evaluation or reset.
    const ATV::semiempirical::NDDOResult& last_result() const;
    /// @return Whether the solver has a converged density for reuse.
    bool has_density() const noexcept;
    void reset_history() override;
    void publish(cpu::Frame& frame, bool forces_requested, bool accumulate) override;
};
} // namespace ATV::cpu::semiempirical
