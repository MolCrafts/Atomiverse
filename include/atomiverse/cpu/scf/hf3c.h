/// @file cpu/scf/hf3c.h
/// @brief Molecular Hartree–Fock with three fixed geometric corrections.
#pragma once

#include <array>
#include <optional>
#include <variant>

#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "atomiverse/electronic/energy_result.h"

namespace ATV::cpu::scf
{
/// @brief HF-3c decomposition [Hartree] and reference convergence record.
struct HF3cResult : ATV::electronic::EnergyResult
{
    double e_hf = 0;  ///< HF/MINIX including nuclear repulsion [Hartree].
    double e_d3 = 0;  ///< Two-body dispersion with BJ damping [Hartree].
    double e_gcp = 0; ///< Geometric counterpoise alone [Hartree].
    double e_srb = 0; ///< Short-range basis correction [Hartree].
    /// @return Sum of the four terms [Hartree].
    [[nodiscard]] double e_tot() const { return energy_ha; }
};

/// @brief Isolated HF-3c energy (Sure and Grimme, doi:10.1002/jcc.23317).
class HF3c
{
  public:
    /// @brief Fix the HF/MINIX reference and convergence controls.
    /// @param charge Molecular charge [e].
    /// @param occupations Explicit alpha and beta counts for UHF, absent for RHF.
    /// @param tol Energy convergence threshold [Hartree].
    /// @param max_iter Maximum SCF iterations.
    explicit HF3c(int charge = 0, std::optional<std::array<int, 2>> occupations = {}, double tol = 1e-9,
                  int max_iter = 100);
    /// @return Molecular charge [e].
    [[nodiscard]] int charge() const;
    /// @return Explicit UHF occupations or no value for RHF.
    [[nodiscard]] std::optional<std::array<int, 2>> occupations() const;
    /// @return SCF energy threshold [Hartree].
    [[nodiscard]] double tol() const;
    /// @return Iteration cap.
    [[nodiscard]] int max_iter() const;
    /// @brief Compute the four terms and publish the converged total only.
    /// @param frame Atomic numbers H–Xe and positions [Å], energy output [eV] in electronic units.
    /// @return Energies [Hartree] and convergence diagnostics.
    /// @throws std::runtime_error if the reference fails to converge.
    HF3cResult calc_energy(Frame& frame);

  private:
    using Reference = std::variant<RHF, UHF>;
    Reference reference_;
};
} // namespace ATV::cpu::scf
