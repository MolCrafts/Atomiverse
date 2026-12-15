/// @file core/planewave/dispersion.h
/// @brief The dispersion term of a plane-wave calculation (both backends).
///
/// A plane-wave `PW` owns at most one geometry-only dispersion correction.
/// It adds to the SCF energy and, through its analytic derivatives, to the
/// forces and the stress; it never changes the density or the bands.
#pragma once

#include <variant>

namespace ATV::pw {

/// @brief Damping function of Grimme's D3 (QE `dftd3_version`).
enum class D3Damping {
    zero, ///< Zero ("original") damping, QE `dftd3_version = 3`.
    bj,   ///< Becke–Johnson (rational) damping, QE `dftd3_version = 4`.
};

/// @brief Grimme DFT-D3 with the PBE parameters of QE 7.6 `Modules/dft-d3`.
///
/// Grimme, Antony, Ehrlich and Krieg, J. Chem. Phys. 132, 154104 (2010);
/// Becke–Johnson damping: Grimme, Ehrlich and Goerigk, J. Comput. Chem. 32,
/// 1456 (2011). Periodic lattice sums follow QE's `pbcedisp`,
/// `pbcthreebody` and `pbcgdisp`. Requires `XCType::PBE` and atomic numbers
/// covered by the shared D3 tables (`dispersion::D3Params::supports_element`).
struct D3 {
    D3Damping damping; ///< Damping function.
    /// @brief Add the Axilrod–Teller–Muto three-body term (QE
    ///        `dftd3_threebody`).
    bool three_body;
};

/// @brief The dispersion term of a `PW`: none, or one model.
///
/// Every model contributes energy, forces and stress; each new model is one
/// more alternative of this variant.
using Dispersion = std::variant<std::monostate, D3>;

} // namespace ATV::pw
