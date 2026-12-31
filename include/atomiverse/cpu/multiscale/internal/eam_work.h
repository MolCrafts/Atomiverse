/// @file cpu/multiscale/internal/eam_work.h
/// @brief Embedded-atom work on a prescribed relative displacement path.
#pragma once

#include <vector>

#include "atomiverse/cpu/multiscale/internal/bond_path.h"
#include "atomiverse/cpu/potentials/eam_potential.h"

namespace ATV::cpu::multiscale::internal
{

struct SiteWork
{
    double jump;   ///< Hard-cutoff embedding energy jumps [eV].
    double raw;    ///< Continuous change in the hard-cutoff site energy [eV].
    double smooth; ///< Continuous change with a quintic switching window [eV].
};

/// @brief Integrate the negative internal force work before applying fixed material weights.
/// @param potential Single-element analytic EAM.
/// @param path Complete incident bonds and their ordered crossings [Angstrom].
///             The switching width must be at least cutoff / 4096.
/// @param order Gauss-Legendre order per subinterval, 8 or 16.
/// @return Unweighted work per site, in path order. The hard-cutoff change is raw + jump.
/// @throws std::invalid_argument For unsupported order, overflow or unresolved quadrature.
[[nodiscard]] std::vector<SiteWork> integrate_eam(const EAMPotential& potential, const BondPath& path, int order);

} // namespace ATV::cpu::multiscale::internal
