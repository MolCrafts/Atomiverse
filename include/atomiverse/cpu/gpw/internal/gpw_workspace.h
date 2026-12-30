/// @file cpu/gpw/internal/gpw_workspace.h
/// @brief Mutable GPW SCF potentials retained for accepted-state derivatives.
#pragma once

#include <array>
#include <vector>

#include "atomiverse/cpu/linalg/matrix.h"

namespace ATV::cpu::pw::internal
{
struct DispersionTerm;
}
namespace ATV::cpu::gpw
{
struct GpwResult;
}
namespace ATV::cpu::gpw::internal
{

struct GpwWorkspace
{
    std::vector<std::array<double, 3>> d2_forces; ///< [Ha/Bohr].
    std::array<double, 6> d2_virial{};            ///< [Ha], diagonal first.
    void apply_d2(pw::internal::DispersionTerm term, GpwResult& result);
    void add_d2_stress(std::array<double, 6>& stress, const std::array<double, 3>& cell,
                       const std::array<bool, 3>& axes) const
    {
        const double volume = cell[0] * cell[1] * cell[2];
        for (int a = 0; a < 3; ++a)
        {
            if (axes[a])
                stress[a] += d2_virial[a] / volume;
        }
    }
    void add_d2_forces(std::vector<std::array<double, 3>>& forces) const
    {
        for (std::size_t i = 0; i < d2_forces.size(); ++i)
        {
            for (int axis = 0; axis < 3; ++axis)
                forces[i][axis] += d2_forces[i][axis];
        }
    }

    std::vector<double> veff;   ///< Restricted fine-grid potential [Ha].
    std::vector<double> veff_a; ///< Collinear alpha potential [Ha].
    std::vector<double> veff_b; ///< Collinear beta potential [Ha].
    std::vector<double> v_es;   ///< Electrostatic potential [Ha].
    /// Per-spin Dudarev potential [Ha]. Net blocks include their on-site
    /// overlap, gross blocks still need the overlap at the evaluation point.
    std::vector<linalg::RealMatrix> plus_u;
    /// Final Bloch density (total for RKS, alpha for UKS).
    std::vector<linalg::CplxMatrix> accepted_P_k;
    std::vector<linalg::CplxMatrix> accepted_P_k_beta;
};

} // namespace ATV::cpu::gpw::internal
