/// @file cpu/gpw/internal/spin_densities.h
/// @brief Densities of a converged solution, one per spin channel, as the
///        forces and the stress use them.
///
/// A closed shell has one channel with two electrons per orbital. Two spin
/// channels have one electron per orbital.
#pragma once

#include <span>
#include <vector>

#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/gpw_workspace.h"
#include "atomiverse/cpu/gpw/internal/kpoints.h"

namespace ATV::cpu::gpw::internal
{

/// @brief Density on the grid, per channel and in total [e/Bohr³].
class GridDensity
{
  public:
    /// @param spins Number of channels.
    /// @param collocate Returns the density of channel s on the grid.
    template <class Collocate>
    GridDensity(int spins, const Collocate& collocate) : channel_{collocate(0)}
    {
        if (spins < 2)
            return;
        channel_[1] = collocate(1);
        sum_.resize(channel_[0].size());
        for (std::size_t g = 0; g < sum_.size(); ++g)
            sum_[g] = channel_[0][g] + channel_[1][g];
    }

    /// @brief Whether there are two channels.
    [[nodiscard]] bool spin_resolved() const { return !channel_[1].empty(); }
    /// @brief Density of channel @p s.
    [[nodiscard]] const std::vector<double>& channel(int s) const { return channel_[s]; }
    /// @brief Density of all electrons.
    [[nodiscard]] const std::vector<double>& total() const { return spin_resolved() ? sum_ : channel_[0]; }

  private:
    std::vector<double> channel_[2];
    std::vector<double> sum_;
};

/// @brief ⟨S²⟩ of a determinant, averaged over the k points:
///        s_z(s_z + 1) + N_β − Σ_k w_k Tr(P_α S P_β S), where the trace is
///        ‖C_α† S C_β‖² of the occupied orbitals. The electron numbers are
///        N_σ = Σ_k w_k Tr(P_σ S), so the moment of a smeared state may be free.
/// @tparam Matrix `linalg::RealMatrix` at Γ, `CplxMatrix` at k points.
/// @param P_alpha Density of the first spin per k point.
/// @param P_beta Density of the second spin per k point.
/// @param S Overlap per k point.
/// @param weights Weight per k point, with sum 1.
/// @return ⟨S²⟩ [ħ²].
template <class Matrix>
double spin_squared(std::span<const Matrix> P_alpha, std::span<const Matrix> P_beta, std::span<const Matrix> S,
                    std::span<const double> weights);

/// @brief Density matrix and energy-weighted density of every k point.
///
/// Takes the densities that built the last potentials when the solver left
/// them in its workspace, and builds them from the orbitals otherwise. The
/// object refers to the result and the workspace, which must outlive it.
class BlochDensities
{
  public:
    /// @param geometry Solved geometry with its k points.
    /// @param cfg Parameters of the solution.
    /// @param scf Orbitals, energies and occupations per k point.
    /// @param workspace Densities of the last potentials.
    /// @throws std::logic_error when the result does not cover the k points.
    BlochDensities(const GpwGeometry& geometry, const GpwDft& cfg, const GpwResult& scf, const GpwWorkspace& workspace);

    /// @brief Number of spin channels.
    [[nodiscard]] int spins() const { return spins_; }
    /// @brief Whether these are the densities of the last potentials.
    [[nodiscard]] bool accepted() const { return accepted_[0] != nullptr; }
    /// @brief Density of channel @p s per k point.
    [[nodiscard]] const std::vector<CplxMatrix>& channel(int s) const
    {
        return accepted_[s] != nullptr ? *accepted_[s] : rebuilt_[s];
    }
    /// @brief Density of all electrons per k point.
    [[nodiscard]] const std::vector<CplxMatrix>& total() const { return spins_ == 2 ? sum_ : channel(0); }
    /// @brief Σ_i f_i ε_i c_i c_i† over both channels per k point [Hartree].
    [[nodiscard]] const std::vector<CplxMatrix>& energy_weighted() const { return energy_weighted_; }

  private:
    int spins_;
    const std::vector<CplxMatrix>* accepted_[2] = {nullptr, nullptr};
    std::vector<CplxMatrix> rebuilt_[2];
    std::vector<CplxMatrix> sum_;
    std::vector<CplxMatrix> energy_weighted_;
};

/// @brief Density of @p density on the grid of @p geometry [e/Bohr³].
/// @param geometry Geometry with its Bloch tables.
/// @param density One matrix per k point.
/// @param eps Precision of the collocation.
/// @param cells Receives the matrices per lattice cell on the product grids,
///        and stays empty on a single grid.
/// @return Grid values.
std::vector<double> bloch_density_on_grid(const GpwGeometry& geometry, const std::vector<CplxMatrix>& density,
                                          double eps, std::vector<std::vector<double>>& cells);

} // namespace ATV::cpu::gpw::internal
