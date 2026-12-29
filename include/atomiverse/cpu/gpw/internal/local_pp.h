/// @file cpu/gpw/internal/local_pp.h
/// @brief GTH local short-range pseudopotential on the grid — the potential and
///        its Hellmann-Feynman force, as one pair.
///
/// V_loc^SR(r) = Σ_A exp(-t_A/2) Σ_k C_k^A t_A^k,  t_A = |r-R_A|²/rloc_A².
///
/// This is collocated on the grid and folded into V_eff, so the integral
/// against the density is shared with the Hartree/XC potential — O(grid) instead
/// of the O(nb²·natoms) per-basis-pair analytic route.
///
/// Use the two functions together. The energy takes V_loc^SR from `ionic_density`, so its gradient
/// needs (a) V_loc^SR in the grid V_eff, which makes the ∂χ/∂R grid term cover the basis-derivative
/// part, and (b) `add_ionic_grid_forces` for the potential that moves with its atom. The analytic
/// per-pair derivative belongs to the undiscretized functional: it differs from the gradient of the
/// grid energy by the discretization error of V_loc^SR, which is large for a hard semicore
/// pseudopotential.
#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/internal/collocate.h"

namespace ATV::cpu::gpw::internal
{

// Return P(t) for the potential or P'(t) - P(t)/2 for its derivative,
// before multiplying by exp(-t/2). Carry the preceding power explicitly
// so the derivative is defined at the nucleus (t = 0).
template <bool Derivative>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline double local_polynomial(const double* coefficients, std::size_t count, double t)
{
    double poly = 0.0;
    double dpoly = 0.0;
    double power = 1.0;
    double previous = 0.0;
    for (std::size_t k = 0; k < count; ++k)
    {
        poly += coefficients[k] * power;
        if constexpr (Derivative)
        {
            if (k > 0)
                dpoly += static_cast<double>(k) * coefficients[k] * previous;
            previous = power;
        }
        power *= t;
    }
    return Derivative ? dpoly - 0.5 * poly : poly;
}

/// @brief Collocate Gaussian ionic cores and optionally the GTH short-range potential.
/// @param grid Real-space grid in Bohr.
/// @param atoms Ionic charges, radii [Bohr] and local coefficients [Ha].
/// @param periodic Use minimum-image displacements.
/// @param local Potential [Ha], or nullptr for analytic local integrals.
/// @return Ionic density [electrons/Bohr³] in grid order.
std::vector<double> ionic_density(const UniformGrid& grid, const std::vector<GpwAtom>& atoms, bool periodic,
                                  std::vector<double>* local);

/// @brief Add the ionic core and optional local GTH Hellmann-Feynman forces.
/// @param grid Real-space mesh [Bohr].
/// @param atoms Ionic charges, radii [Bohr] and local coefficients [Ha].
/// @param periodic Use minimum-image displacements.
/// @param v_es Electrostatic potential [Ha] on the mesh.
/// @param rho Electron density [e/Bohr³], or nullptr for analytic local integrals.
/// @param forces Force accumulators [Ha/Bohr], one per atom.
void add_ionic_grid_forces(const UniformGrid& grid, const std::vector<GpwAtom>& atoms, bool periodic,
                           const std::vector<double>& v_es, const std::vector<double>* rho,
                           std::vector<std::array<double, 3>>& forces);
} // namespace ATV::cpu::gpw::internal
