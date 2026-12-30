#pragma once

#include "atomiverse/cpu/planewave/pw.h"
#include <string>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::pw
{
/// @brief Orbital weights and projected electron counts on the integration mesh.
struct ProjectedBandsResult
{
    double energy_ha = 0;    ///< SCF free energy per cell [Ha].
    double e_entropy_ha = 0; ///< Included −TS term [Ha].
    bool scf_converged = false;
    std::vector<std::array<double, 3>> kfrac; ///< Fractional reciprocal coordinates.
    std::vector<double> k_weights;            ///< Normalized integration weights.
    std::vector<std::string> spins;           ///< Restricted or up and down.
    std::vector<std::size_t> atom_indices;    ///< Frame row for each orbital, zero based.
    std::vector<int> atomic_numbers;          ///< Nuclear charge for each orbital.
    std::vector<int> radial_ordinals;         ///< One-based orbital channel in the potential.
    std::vector<int> angular_momenta;         ///< Orbital l.
    std::vector<std::string> harmonics;       ///< Global Cartesian real harmonics.
    std::vector<std::size_t> band_counts;     ///< Valid bands per spin repeated at every k.
    xt::xtensor<double, 3> eigenvalues_ha;    ///< [spin,k,band], NaN for absent bands.
    xt::xtensor<double, 3> occupations;       ///< Signed f including spin degeneracy, excluding k weights.
    xt::xtensor<double, 4> weights;           ///< Squared projections [spin,k,band,orbital].
    xt::xtensor<double, 2> populations;       ///< Projected electrons [spin,atom].
};

namespace internal
{
/// Project the certified blocks of the entire mesh without repeating the ground-state solve.
ProjectedBandsResult project_bands(const PWSetup& setup, const FinalBandState& state, bool spin_polarized);
} // namespace internal

/// @brief Symmetric Löwdin projection onto scalar norm-conserving pseudo-atomic orbitals.
class ProjectedBands
{
  public:
    /// @brief Solve once and project the certified bands of the frozen SCF Hamiltonian.
    /// @param method PW settings, including the integration mesh and filling.
    /// @param frame Periodic structure (electronic length unit Å).
    /// @return Owned weights, SCF energies [Ha] and populations [electrons].
    /// @throws std::invalid_argument for incomplete or dependent atomic bases.
    /// @throws std::runtime_error if the SCF or final band solve fails.
    [[nodiscard]] ProjectedBandsResult compute(const PW& method, const Frame& frame) const;
};
} // namespace ATV::cpu::pw
