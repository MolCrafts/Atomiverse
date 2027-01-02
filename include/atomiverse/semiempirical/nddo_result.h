/// @file semiempirical/nddo_result.h
/// @brief Backend-independent NDDO method identity and physical results.
#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/electronic/energy_result.h"

namespace ATV::semiempirical
{

/// @brief NDDO parameter family; the fitted Hamiltonian identity.
enum class SemiEmpiricalMethod
{
    AM1,
    RM1,
    MNDO,
    PM3,
    PDDGPM3
};

/// @brief Physical results of an NDDO method; no execution workspace.
///
/// A method lends this result until its next evaluation, rebuild or reset.
/// Copy it to keep a snapshot. Orbital energies and gaps always use eV.
/// For orbital spectra, restricted solves fill the unprefixed channel, unrestricted solves the
/// alpha and beta channels. Unavailable channels have empty vectors. A gap
/// is NaN unless that channel has both occupied and empty levels.
struct NDDOResult : ATV::electronic::EnergyResult
{
    SemiEmpiricalMethod method = SemiEmpiricalMethod::AM1;
    /// @brief `energy_ha` in eV.
    double total_energy_ev = 0.0;
    /// @brief Heat of formation [kcal/mol], NaN until convergence.
    double heat_of_formation_kcal_mol = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> mulliken_charges;
    /// @brief Nuclear Cartesian forces [eV/Å], layout (fx0,fy0,fz0, fx1, …).
    /// Empty unless the method's force evaluation succeeds.
    std::vector<double> forces_ev_a;
    std::string reference;
    /// @brief Cartesian dipole [D] about the unwrapped input origin.
    /// Origin dependent for ions. Absent if unavailable, including after failure.
    std::optional<std::array<double, 3>> dipole_debye;

    /// @brief Magnitude of the total molecular dipole.
    /// @return Norm [D], or no value when the vector is absent.
    [[nodiscard]] std::optional<double> dipole_norm_debye() const
    {
        if (!dipole_debye)
            return std::nullopt;
        const auto& [x, y, z] = *dipole_debye;
        return std::hypot(x, y, z);
    }

    /// @brief Converged spin-summed AO density [e], empty when unavailable.
    /// Lower triangle by row, index i*(i+1)/2+j for i >= j (zero based).
    /// Frame atom order, then s and, where present, px, py, pz.
    std::vector<double> packed_density;
    /// @brief Unrestricted alpha density [e] in the same packing, otherwise empty.
    std::vector<double> packed_alpha_density;
    /// @brief Unrestricted beta density [e] in the same packing, otherwise empty.
    std::vector<double> packed_beta_density;

    /// @brief Ascending eigenvalues of the final restricted Fock matrix [eV].
    std::vector<double> orbital_energies_ev;
    /// @brief Restricted orbital populations [e], two or zero per level.
    std::vector<double> occupations;
    /// @brief Restricted LUMO energy minus HOMO energy [eV].
    double homo_lumo_gap_ev = std::numeric_limits<double>::quiet_NaN();
    /// @brief Alpha valence electron count [e] when UHF diagnostics are available.
    std::optional<int> n_alpha;
    /// @brief Beta valence electron count [e]. Zero for an empty beta channel.
    std::optional<int> n_beta;
    /// @brief Alpha minus beta population per atom [e] in Frame order, empty if unavailable.
    std::vector<double> spin_populations;
    /// @brief UHF expectation of total spin squared [ℏ²], absent if unavailable.
    std::optional<double> spin_squared;

    /// @brief Ascending alpha Fock eigenvalues [eV].
    std::vector<double> alpha_orbital_energies_ev;
    /// @brief Alpha orbital populations [e], one or zero per level.
    std::vector<double> alpha_occupations;
    /// @brief Alpha LUMO energy minus alpha HOMO energy [eV].
    double alpha_homo_lumo_gap_ev = std::numeric_limits<double>::quiet_NaN();
    /// @brief Ascending beta Fock eigenvalues [eV].
    std::vector<double> beta_orbital_energies_ev;
    /// @brief Beta orbital populations [e], one or zero per level.
    std::vector<double> beta_occupations;
    /// @brief Beta LUMO energy minus beta HOMO energy [eV].
    double beta_homo_lumo_gap_ev = std::numeric_limits<double>::quiet_NaN();
};

} // namespace ATV::semiempirical
