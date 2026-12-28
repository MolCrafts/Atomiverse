/// @file cpu/electronic/spectrum.h
/// @brief Band edges, density of states and band path from eigenvalues alone.
///
/// Shared by the plane-wave and Gaussian-basis `Bands` and `Dos`. Energies may
/// be in any one unit; the result has the same unit.
#pragma once

#include <array>
#include <vector>

namespace ATV::cpu::electronic {

/// @brief One band edge and where it is.
struct BandEdge {
    double energy = 0; ///< Eigenvalue.
    int k = -1;        ///< k-point index, −1 when there is no such edge.
    int band = -1;     ///< Zero-based band index, −1 likewise.
    int spin = 0;      ///< Spin channel passed to `BandEdges::scan`.
};

/// @brief Highest occupied and lowest empty state of a spectrum.
struct BandEdges {
    BandEdge valence;    ///< Highest occupied state.
    BandEdge conduction; ///< Lowest empty state.

    /// @brief Include one spin channel. Call once per channel.
    ///
    /// Equal extrema keep the first state seen.
    /// @param eigenvalues `[ik][ib]`, ascending in `ib`.
    /// @param n_occ Occupied bands of this channel (≥ 0).
    /// @param spin Channel index to record.
    /// @throws std::invalid_argument for no k-points, a negative `n_occ`, fewer
    ///         than `n_occ` bands or a nonfinite edge.
    void scan(const std::vector<std::vector<double>>& eigenvalues, int n_occ,
              int spin = 0);

    /// @brief Conduction minus valence edge. Negative when bands overlap.
    /// @return Gap in the unit of the eigenvalues.
    /// @throws std::invalid_argument when no occupied or no empty state was
    ///         scanned.
    double gap() const;
};

/// @brief Gaussian-broadened density of states on a uniform grid.
///
/// \(D(E_i)=\sum_n w_n\,g\,(\sqrt{2\pi}\sigma)^{-1}
/// e^{-(E_i-\varepsilon_n)^2/2\sigma^2}\), all tails included.
/// @param eigenvalues Flat list of states.
/// @param weights k-point weight of each state.
/// @param e_min First grid point.
/// @param e_max Last grid point.
/// @param n_bins Number of grid points (≥ 2).
/// @param sigma Gaussian width (> 0).
/// @param energy Output grid.
/// @param dos Output density [states per energy unit].
/// @param spin_degeneracy g: 2 for a closed shell, 1 for one spin channel.
/// @throws std::invalid_argument for mismatched lengths or a bad grid.
void gaussian_dos(const std::vector<double>& eigenvalues,
                  const std::vector<double>& weights, double e_min,
                  double e_max, int n_bins, double sigma,
                  std::vector<double>& energy, std::vector<double>& dos,
                  double spin_degeneracy);

/// @brief Trapezoid integral of a density of states up to a cutoff.
/// @param energy Finite, strictly increasing grid; the spacing may vary.
/// @param dos Density at each grid point.
/// @param e_cut Upper limit. Beyond the grid the whole grid is integrated.
/// @return Number of states.
/// @throws std::invalid_argument for mismatched, short, nonfinite or unordered
///         input or a NaN cutoff.
double integrate_dos_to(const std::vector<double>& energy,
                        const std::vector<double>& dos, double e_cut);

/// @brief Path Γ–X–W–L–Γ–K of the face-centred cubic Brillouin zone.
/// @param n_seg Points per segment, both ends included (≥ 2). Segments share
///        their joints.
/// @return Fractional coordinates in the primitive reciprocal lattice.
/// @throws std::invalid_argument for `n_seg` < 2.
std::vector<std::array<double, 3>> fcc_band_path(int n_seg);

} // namespace ATV::cpu::electronic
