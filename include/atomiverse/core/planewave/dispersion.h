/// @file core/planewave/dispersion.h
/// @brief The dispersion term of a plane-wave calculation (both backends).
///
/// A plane-wave `PW` owns at most one dispersion correction.
/// It adds to the SCF energy and, through its analytic derivatives, to the
/// forces and the stress. TS also changes the density and bands.
#pragma once

#include <map>
#include <variant>

#include "atomiverse/core/dispersion/dftd2_parameters.h"

namespace ATV::pw
{

/// @brief Damping function of Grimme's D3.
enum class D3Damping
{
    zero, ///< Zero ("original") damping.
    bj,   ///< Becke–Johnson (rational) damping.
};

/// @brief Grimme DFT-D3 with the PBE parameters.
///
/// Grimme, Antony, Ehrlich and Krieg, J. Chem. Phys. 132, 154104 (2010);
/// Becke–Johnson damping: Grimme, Ehrlich and Goerigk, J. Comput. Chem. 32,
/// 1456 (2011). Pair, three-body and gradient terms are periodic lattice sums.
/// Requires `XCType::PBE` and atomic numbers covered by the shared D3 tables
/// (`dispersion::D3Params::supports_element`).
struct D3
{
    D3Damping damping; ///< Damping function.
    /// @brief Add the Axilrod–Teller–Muto three-body term.
    bool three_body;
};

/// @brief Grimme's PBE global scale s6 = 0.75 (J. Comput. Chem. 27, 1787
///        (2006)).
inline constexpr double kD2PbeScale = 0.75;
/// @brief Default pair-image cutoff [Bohr].
inline constexpr double kD2DefaultCutoffBohr = 200;

/// @brief Grimme DFT-D2.
///
/// S. Grimme, J. Comput. Chem. 27, 1787 (2006). Pair energy
/// E_ij = −s6 C6_ij f(r)/r⁶ with C6_ij = √(C6_i C6_j) and the Fermi damping
/// f = 1/(1 + exp(−20 (r/(R0_i + R0_j) − 1))), summed over every pair and
/// periodic image within `cutoff_bohr`. Atomic C6 and R0 come from
/// `dispersion::kD2Elements` unless `elements` replaces them. D2 does not
/// depend on the functional: `scale` is the functional's s6.
struct D2
{
    /// @brief Global scale s6 (`kD2PbeScale` for PBE).
    double scale;
    /// @brief Inclusive pair-image cutoff [Bohr] (default
    ///        `kD2DefaultCutoffBohr`).
    double cutoff_bohr;
    /// @brief Per-element parameters replacing the tabulated ones, keyed by
    ///        atomic number: C6 [Ry Bohr⁶] and R0 [Bohr].
    std::map<int, dispersion::D2Element> elements;
};

/// @brief Periodic self-consistent Tkatchenko–Scheffler dispersion for
/// PBE with norm-conserving UPF atomic densities (Z = 1..18).
/// The total valence density determines a common local potential for
/// every occupied spin channel and k point.
struct TS
{
    /// @brief Absolute convergence threshold per translation shell [Ha].
    double shell_tolerance_ha = 1e-8;
};

/// @brief The dispersion term of a `PW`: none, or one model.
///
/// Every model contributes energy, forces and stress; each new model is one
/// more alternative of this variant.
using Dispersion = std::variant<std::monostate, D3, D2, TS>;

} // namespace ATV::pw
