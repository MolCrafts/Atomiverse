/// @file cpu/planewave/internal/restricted_bands.h
/// @brief Mesh-wide band energies, Fermi level and occupations of a
///        restricted (closed-shell) smeared PW SCF.
///
/// Shared by the CPU and CUDA restricted metallic-smearing loops: both store
/// each k-point's lowest eigenvalues, fill one chemical potential across the
/// whole k mesh and publish the same free-energy fields.
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/electronic/smearing.h"
#include <cstddef>
#include <span>
#include <vector>

namespace ATV {
namespace cpu {
namespace pw {
struct PWResult;
namespace internal {

/// @brief Band energies and occupations of one restricted smeared sweep.
///
/// Occupations are per band in [0, 2] (or signed for Methfessel–Paxton) and
/// exclude the k-point weight, which enters the density and band sum once.
class RestrictedBands {
  public:
    /// @brief Hold `points` k-points, each initially without bands.
    /// @param points Number of k-points of the mesh.
    explicit RestrictedBands(std::size_t points);

    /// @brief Store the lowest eigenvalues of one k-point.
    /// @param point k-point index (0-based).
    /// @param eigenvalues Ascending band energies [Ha].
    /// @param bands Number of bands kept (extra eigenvalues are dropped).
    void store(std::size_t point, std::span<const AccReal> eigenvalues,
               int bands);

    /// @brief Band energies of one k-point.
    /// @param point k-point index (0-based).
    /// @return The stored eigenvalues [Ha].
    std::span<const AccReal> energies(std::size_t point) const {
        return energies_.at(point);
    }

    /// @brief Refine the restricted FD population after the QE bisection.
    /// @param spectrum Band energies [Ha].
    /// @param weights One k-point weight per band.
    /// @param electrons Target electron count.
    /// @param width Smearing width [Ha].
    /// @param mu Bracketed chemical potential [Ha].
    /// @return Corrected chemical potential [Ha], unchanged on a plateau.
    static AccReal refine_mu(std::span<const AccReal> spectrum,
                             std::span<const AccReal> weights,
                             AccReal electrons, AccReal width, AccReal mu);

    /// @brief Solve for the Fermi level and fill every band of the mesh.
    /// @param weights k-point weights (sum 1), one per stored k-point.
    /// @param electrons Valence electron count.
    /// @param width_ha Smearing width [Ha].
    /// @param kind Smearing function.
    /// @param order Methfessel–Paxton order (ignored by other kinds).
    void fill(std::span<const AccReal> weights, int electrons, AccReal width_ha,
              electronic::Smearing kind, int order);

    /// @brief Occupations of every band in mesh order (k-major).
    /// @return Per-band occupations from the last fill() (no k weight).
    std::span<const AccReal> occupations() const { return occupations_; }

    /// @brief Occupations of one k-point's bands.
    /// @param point k-point index (0-based).
    /// @return Occupations from the last fill(), one per stored band.
    std::span<const AccReal> occupation_row(std::size_t point) const;

    /// @brief Weighted band energy Σ_k w_k Σ_b f_kb ε_kb of the last fill().
    /// @return Band energy [Ha].
    AccReal band_energy_ha() const noexcept { return band_energy_ha_; }

    /// @brief Write energy, Fermi level, occupied count and −TS to a result.
    /// @param result Destination (energies in Ry and Ha as PWResult defines).
    /// @param ks_energy_ha Kohn–Sham energy without the smearing term [Ha].
    void publish(PWResult& result, AccReal ks_energy_ha) const;

  private:
    std::vector<std::vector<AccReal>> energies_;
    std::vector<std::size_t> offsets_;
    std::vector<AccReal> occupations_;
    AccReal band_energy_ha_ = 0;
    AccReal mu_ha_ = 0, n_occ_ = 0, entropy_energy_ha_ = 0;
};

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
