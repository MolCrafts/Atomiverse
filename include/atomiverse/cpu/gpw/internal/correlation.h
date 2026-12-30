/// @file cpu/gpw/internal/correlation.h
/// @brief Correlation on GPW orbitals: MP2, direct RPA and spectral G0W0.
///
/// One set of kernels serves real orbitals at Γ and complex Bloch orbitals,
/// closed shells and two spins. Everything starts from the pair densities
/// \(\rho_{pq}=\psi_p^*\psi_q\) and their Coulomb potentials on the grid
/// (Del Ben, Hutter, VandeVondele, J. Chem. Theory Comput. 8, 4177 (2012)).
#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <vector>

#include "atomiverse/cpu/gpw/g0w0.h"
#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/linalg/matrix.h"

namespace ATV::cpu::gpw::internal
{

/// @brief Orbitals of one spin at every k point.
/// @tparam T double at Γ, std::complex<double> for Bloch orbitals.
template <class T>
struct OrbitalChannel
{
    int n_occ = 0;                             ///< Occupied orbitals, which come first.
    int n_virt = 0;                            ///< Virtual orbitals of the excitations, which come next.
    std::vector<std::vector<T>> values;        ///< Per k point: orbitals × grid points, by rows.
    std::vector<std::vector<double>> energies; ///< Per k point: orbital energies [Hartree].

    [[nodiscard]] int pairs() const { return n_occ * n_virt; }
    [[nodiscard]] const T* orbital(int k, int p) const
    {
        const std::size_t npts = values[k].size() / energies[k].size();
        return values[k].data() + static_cast<std::size_t>(p) * npts;
    }
};

/// @brief Converged orbitals that a correlation method starts from.
template <class T>
struct CorrelationOrbitals
{
    UniformGrid grid;
    bool isolated = false;                     ///< Truncated Coulomb interaction of an isolated cell.
    std::vector<OrbitalChannel<T>> channels;   ///< One for a closed shell, else α and β.
    std::vector<std::array<double, 3>> k_frac; ///< Uniform mesh of fractional k points with equal weights.

    [[nodiscard]] int nk() const { return static_cast<int>(k_frac.size()); }
    /// @brief Electrons per orbital.
    [[nodiscard]] double degeneracy() const { return channels.size() == 1 ? 2.0 : 1.0; }
};

/// @brief Values of the columns [first, first + count) of @p C on the grid.
/// @return Orbitals × grid points, by rows.
/// @throws std::invalid_argument when a column does not exist.
std::vector<double> orbitals_on_grid(const CompactBasisGrid& basis, const linalg::RealMatrix& C, int first, int count);

/// @brief Values of the Bloch orbitals [first, first + count) at k point @p ik.
std::vector<std::complex<double>> orbitals_on_grid(const KpointBasisGrid& basis, int ik, const linalg::CplxMatrix& C,
                                                   int first, int count);

/// @brief How the repulsion integrals are assembled.
enum class PairAssembly
{
    stored, ///< Keep the potential of every pair and contract blocks of pairs.
    direct  ///< Keep one potential at a time.
};

/// @brief MP2 correlation energy [Hartree] by the spins of the two electrons.
struct Mp2Energies
{
    double opposite_spin = 0.0;
    double same_spin = 0.0;
};

/// @brief Second-order energy, with momentum conservation
///        k_b = k_i + k_j − k_a.
/// @return Energy per cell.
/// @throws std::invalid_argument when the mesh does not contain k_b.
template <class T>
Mp2Energies mp2_energies(const CorrelationOrbitals<T>& orbitals, PairAssembly assembly);

/// @brief Direct RPA in the plasmon formula ½ (Σ Ω − Tr A).
struct RpaEnergy
{
    double correlation = 0.0;        ///< [Hartree].
    double trace = 0.0;              ///< Tr A, averaged over the momentum transfers [Hartree].
    std::vector<double> excitations; ///< Ω of every momentum transfer, ascending [Hartree].
};

/// @brief Direct RPA energy per cell, averaged over the momentum transfers
///        q = k_a − k_i of the mesh.
/// @throws std::invalid_argument for a mesh that is not uniform.
/// @throws std::runtime_error for a vanishing gap or an unstable response.
template <class T>
RpaEnergy rpa_energy(const CorrelationOrbitals<T>& orbitals, PairAssembly assembly);

/// @brief G0W0 levels of the first channel, per k point and orbital [Hartree].
struct Quasiparticles
{
    std::vector<std::vector<double>> energies;
    std::vector<std::vector<double>> exchange; ///< Diagonal of Σ_x.
    std::vector<std::vector<double>> xc;       ///< Diagonal of the local v_xc.
    bool converged = true;                     ///< Whether every equation was solved.
};

/// @brief Pair solved rows with their reference bands and locate the direct and indirect gaps.
G0W0Result report_levels(Quasiparticles levels, std::vector<std::vector<double>> reference, int n_occ);

/// @brief Diagonal G0W0 with the direct RPA poles of the screening.
/// @param orbitals Channels with all orbitals whose level is wanted.
/// @param v_xc Local exchange-correlation potential of the first channel on
///        the grid [Hartree].
/// @param exchange Boundary treatment of the exchange interaction.
/// @throws std::invalid_argument for a mesh that is not uniform along the axes
///         of the cell.
/// @throws std::runtime_error for a vanishing gap or an unstable response.
template <class T>
Quasiparticles quasiparticles(const CorrelationOrbitals<T>& orbitals, const std::vector<double>& v_xc,
                              G0W0Exchange exchange = G0W0Exchange::crystal);

} // namespace ATV::cpu::gpw::internal
